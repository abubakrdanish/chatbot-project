import os
import json
import logging
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import faiss
import pyodbc
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_mssql_conn_str, FAISS_CHAT_INDEX_PATH, FAISS_CHAT_METADATA_PATH, EMBED_DIM
from google import genai

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY is required.")

gemini_client = genai.Client(api_key=google_api_key)
embedding_model_name = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")
embedding_dim = EMBED_DIM
logger.info(f"Embedding model: {embedding_model_name}, dim: {embedding_dim}")

CONN_STR             = get_mssql_conn_str()
FAISS_INDEX_PATH     = os.getenv("FAISS_CHAT_INDEX_PATH",    FAISS_CHAT_INDEX_PATH)
PRODUCT_METADATA_PATH = os.getenv("FAISS_CHAT_METADATA_PATH", FAISS_CHAT_METADATA_PATH)


# ---------------------------------------------------------------------------
# Load / init helpers
# ---------------------------------------------------------------------------

def load_existing_data():
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(PRODUCT_METADATA_PATH):
        try:
            logger.info("Loading existing FAISS index and metadata.")
            index = faiss.read_index(FAISS_INDEX_PATH)
            with open(PRODUCT_METADATA_PATH, "r", encoding="utf-8") as f:
                product_metadata = json.load(f)
            if not isinstance(index, faiss.IndexIDMap):
                logger.warning("Existing index is not IndexIDMap — forcing full rebuild.")
                return None, []
            return index, product_metadata
        except Exception as e:
            logger.warning(f"Could not load existing files, rebuilding. Error: {e}")
    return None, []


# ---------------------------------------------------------------------------
# Database fetch — uses ALL relevant tables from the schema
# ---------------------------------------------------------------------------

def fetch_product_data():
    """
    Fetches enriched product data joining:
      Products, Product_Variants, Shops, Brands, Product_Images,
      Product_Popularity (pp_score, pp_wishlists, pp_purchases, pp_rating),
      Store_Categories (human-readable shop category name),
      Collections + Collection_Products (which collections each product belongs to),
      product_tags (for richer semantic search)

    All of these exist in the DB schema and add meaningful signal for
    the embedding text — no hardcoded values, pure DB-driven enrichment.
    """
    sql = """
        SELECT
            -- ── Product core (0-19) ──────────────────────────────────────
            p.product_id,
            p.product_name,
            p.product_shopify_category,
            p.product_custom_category_id,
            p.product_custom_category,
            p.product_custom_category_hierarchy,   -- NEW: full hierarchy e.g. "Clothing > Women > Kurtas"
            p.product_metafields,
            p.product_shopify_id,
            p.product_shop_id,
            p.product_description,
            p.product_image_url,
            p.product_is_active,
            p.product_tags,                         -- NEW: Shopify product tags
            p.product_rating,
            p.product_is_adult,
            p.created_date,
            p.created_at,
            p.updated_at,

            -- ── Variant (18-35) ──────────────────────────────────────────
            v.variant_id,
            v.variant_shopify_id,
            v.variant_price,
            v.variant_discounted_price,
            v.variant_discount_end_date,
            v.variant_discount_start_date,
            v.variant_compare_at_price,
            v.variant_quantity,
            v.variant_color,
            v.variant_image_url        AS variant_image,
            v.variant_product_id,
            v.variant_name,
            v.variant_inventory_id,
            v.variant_option_key_one,
            v.variant_option_value_one,
            v.variant_option_key_two,
            v.variant_option_value_two,
            v.variant_option_key_third,
            v.variant_option_value_third,
            v.variant_is_active,
            v.created_at               AS variant_created_at,
            v.updated_at               AS variant_updated_at,

            -- ── Shop (40-42) ──────────────────────────────────────────────
            s.shop_name,
            s.shop_description,         -- NEW: shop description adds context
            s.shop_rating,              -- NEW: shop-level rating signal

            -- ── Brand (43) ───────────────────────────────────────────────
            b.brand_name,

            -- ── Images (44-48) ───────────────────────────────────────────
            i.product_image_id,
            i.product_image_url_low,
            i.product_image_url_medium,
            i.product_image_url_high,
            i.product_image_url        AS product_main_image_url,
            i.product_image_position,  -- NEW: for ordering gallery

            -- ── Popularity (50-55) ────────────────────────────────────────
            pp.pp_wishlists,            -- NEW: wishlist count
            pp.pp_carts,                -- NEW: add-to-cart count
            pp.pp_purchases,            -- NEW: purchase count
            pp.pp_rating,               -- NEW: computed popularity rating
            pp.pp_review_count,         -- NEW: number of reviews
            pp.pp_score,                -- NEW: composite popularity score

            -- ── Store category name (56) ─────────────────────────────────
            sc.category_name           AS store_category_name,  -- NEW: "Fashion", "Electronics" etc.

            -- ── Collections the product belongs to (57) ──────────────────
            -- Aggregated as comma-separated string to avoid row explosion
            -- We handle this in a separate query below for efficiency
            s.shop_category            AS shop_category_id      -- keep raw ID too

        FROM dbo.Products p
        LEFT JOIN dbo.Product_Variants v
            ON p.product_id = v.variant_product_id
            AND v.variant_is_active = 1
        LEFT JOIN dbo.Shops s
            ON p.product_shop_id = s.shop_id
        LEFT JOIN dbo.Brands b
            ON p.product_brand_id = b.brand_id
        LEFT JOIN dbo.Product_Images i
            ON p.product_id = i.product_image_product_id
        LEFT JOIN dbo.Product_Popularity pp
            ON p.product_id = pp.pp_product_id
        LEFT JOIN dbo.Store_Categories sc
            ON s.shop_category = sc.category_id
        WHERE
            p.product_is_active  = 1
            AND p.product_delisted = 0
            AND s.shop_is_active  = 1
            AND s.shop_delisted   = 0
        ORDER BY p.product_id, v.variant_id, i.product_image_id
    """

    # Second query: collection memberships per product (avoids row explosion in main query)
    collections_sql = """
        SELECT
            cp.collection_local_product_id AS product_id,
            STRING_AGG(c.collection_name, ', ') AS collection_names
        FROM dbo.Collection_Products cp
        JOIN dbo.Collections c ON cp.collection_id = c.collection_id
        GROUP BY cp.collection_local_product_id
    """

    try:
        with pyodbc.connect(CONN_STR) as conn:
            cursor = conn.cursor()
            logger.info("Connected to database.")

            cursor.execute(sql)
            products_data = cursor.fetchall()
            logger.info(f"Fetched {len(products_data)} raw product rows.")

            # Fetch collection memberships
            collections_map = {}
            try:
                cursor.execute(collections_sql)
                for row in cursor.fetchall():
                    collections_map[row[0]] = row[1]
                logger.info(f"Fetched collection memberships for {len(collections_map)} products.")
            except Exception as e:
                logger.warning(f"Could not fetch collections (STRING_AGG may need SQL Server 2017+): {e}")

            return products_data, collections_map
    except Exception as e:
        logger.error(f"Database error: {e}")
        raise


# ---------------------------------------------------------------------------
# Structure raw rows into product dicts
# ---------------------------------------------------------------------------

def process_and_structure_data(products_data, collections_map: dict):
    """
    Flattens the one-to-many rows into one dict per product.
    Column index positions match the SELECT above exactly.
    """
    processed = {}

    for row in products_data:
        product_id = row[0]

        if product_id not in processed:
            processed[product_id] = {
                # Core product
                "product_id":                      row[0],
                "product_name":                    row[1],
                "product_shopify_category":        row[2],
                "product_custom_category_id":      row[3],
                "product_custom_category":         row[4],
                "product_custom_category_hierarchy": row[5],   # NEW
                "product_metafields":              row[6],
                "product_shopify_id":              row[7],
                "product_shop_id":                 row[8],
                "product_description":             row[9],
                "product_image_url":               row[10],
                "product_is_active":               row[11],
                "product_tags":                    row[12],    # NEW
                "product_rating":                  row[13],
                "product_is_adult":                bool(row[14]),
                "created_date":                    row[15],
                "created_at":                      row[16],
                "updated_at":                      row[17],
                # Shop
                "shop_name":                       row[40],
                "shop_description":                row[41],    # NEW
                "shop_rating":                     float(row[42]) if row[42] else 0.0,  # NEW
                # Brand
                "product_brand":                   str(row[43]) if row[43] else None,
                # Popularity  (may be None if no popularity record yet)
                "pp_wishlists":    int(row[50]) if row[50] is not None else 0,    # NEW
                "pp_carts":        int(row[51]) if row[51] is not None else 0,    # NEW
                "pp_purchases":    int(row[52]) if row[52] is not None else 0,    # NEW
                "pp_rating":       float(row[53]) if row[53] is not None else 0.0, # NEW
                "pp_review_count": int(row[54]) if row[54] is not None else 0,    # NEW
                "pp_score":        float(row[55]) if row[55] is not None else 0.0, # NEW
                # Store category name
                "store_category_name": row[56],                # NEW  e.g. "Fashion"
                "shop_category_id":    row[57],
                # Collections (filled below)
                "collection_names":    collections_map.get(product_id, ""),  # NEW
                # Lists
                "variants":       [],
                "product_images": [],
                "_seen_variants": set(),
                "_seen_images":   set(),
            }

        # Variants (indices 18-39)
        variant_id = row[18]
        if variant_id is not None and variant_id not in processed[product_id]["_seen_variants"]:
            processed[product_id]["variants"].append({
                "variant_id":                row[18],
                "variant_shopify_id":        row[19],
                "variant_price":             row[20],
                "variant_discounted_price":  row[21],
                "variant_discount_end_date": row[22],
                "variant_discount_start_date": row[23],
                "variant_compare_at_price":  row[24],
                "variant_quantity":          row[25],
                "variant_color":             row[26],
                "variant_image_url":         row[27],
                "variant_product_id":        row[28],
                "variant_name":              row[29],
                "variant_inventory_id":      row[30],
                "variant_option_key_one":    row[31],
                "variant_option_value_one":  row[32],
                "variant_option_key_two":    row[33],
                "variant_option_value_two":  row[34],
                "variant_option_key_third":  row[35],
                "variant_option_value_third": row[36],
                "variant_is_active":         bool(row[37]),
                "created_at":                row[38],
                "updated_at":                row[39],
            })
            processed[product_id]["_seen_variants"].add(variant_id)

        # Images (indices 44-49)
        image_id = row[44]
        if image_id is not None and image_id not in processed[product_id]["_seen_images"]:
            processed[product_id]["product_images"].append({
                "image_id":   row[44],
                "url_low":    row[45],
                "url_medium": row[46],
                "url_high":   row[47],
                "url":        row[48],
                "position":   row[49],
            })
            processed[product_id]["_seen_images"].add(image_id)

    # Clean up helper sets
    for pid in processed:
        del processed[pid]["_seen_variants"]
        del processed[pid]["_seen_images"]
        # Sort images by position so gallery order is consistent
        processed[pid]["product_images"].sort(key=lambda x: x.get("position") or 0)

    logger.info(f"Structured {len(processed)} unique products.")
    return processed


# ---------------------------------------------------------------------------
# Build embedding text — richer, fully schema-driven
# ---------------------------------------------------------------------------

def create_embedding_texts(product_list):
    """
    Constructs the richest possible embedding text for each product using
    every useful signal from the DB schema. Nothing hardcoded — all text
    comes from actual column values.

    Signals used:
      - product_name, brand, shop_name                    (identity)
      - product_custom_category_hierarchy                 (full category path)
      - store_category_name                               (top-level store type)
      - collection_names                                  (curated groupings)
      - product_tags                                      (Shopify tags — very rich)
      - product_description                               (long-form description)
      - variant option keys + values                      (Size, Color, Material…)
      - price range (min/max across variants)             (budget matching)
      - popularity signals (pp_score, pp_purchases)       (social proof)
    """
    texts = []
    for p in product_list:
        name  = p.get("product_name", "") or ""
        brand = p.get("product_brand", "") or ""
        shop  = p.get("shop_name", "") or ""

        product_title = f"{name} by {brand}" if brand.strip() else name

        # Category hierarchy e.g. "Clothing > Women > Kurtas"
        hierarchy = p.get("product_custom_category_hierarchy", "") or \
                    p.get("product_custom_category", "") or \
                    p.get("product_shopify_category", "")

        store_cat  = p.get("store_category_name", "") or ""      # "Fashion", "Electronics"
        collections = p.get("collection_names", "") or ""        # "Summer Sale, New Arrivals"
        tags        = p.get("product_tags", "") or ""            # "cotton, casual, women, summer"
        description = p.get("product_description", "") or ""

        # All variant option key-value pairs (Size=M, Color=Red, Material=Cotton…)
        variant_attrs: set = set()
        prices = []
        for v in p.get("variants", []):
            for key_f, val_f in [
                ("variant_option_key_one",   "variant_option_value_one"),
                ("variant_option_key_two",   "variant_option_value_two"),
                ("variant_option_key_third", "variant_option_value_third"),
            ]:
                k = v.get(key_f)
                val = v.get(val_f)
                if k and val:
                    variant_attrs.add(f"{k}: {val}")
            if v.get("variant_color"):
                variant_attrs.add(f"Color: {v['variant_color']}")
            # Price range
            eff_price = v.get("variant_discounted_price") or v.get("variant_price")
            if eff_price:
                try:
                    prices.append(float(eff_price))
                except (TypeError, ValueError):
                    pass

        variant_text = ", ".join(sorted(variant_attrs))

        price_text = ""
        if prices:
            lo, hi = int(min(prices)), int(max(prices))
            price_text = f"PKR {lo}" if lo == hi else f"PKR {lo}–{hi}"

        # Popularity hint — helps surface trending items
        popularity_text = ""
        pp_score = p.get("pp_score", 0) or 0
        if pp_score > 0:
            popularity_text = f"Popularity score: {pp_score:.1f}"

        parts = [
            f"Product: {product_title}",
            f"Shop: {shop}",
            f"Category: {hierarchy}" if hierarchy else None,
            f"Store type: {store_cat}" if store_cat else None,
            f"Collections: {collections}" if collections else None,
            f"Tags: {tags}" if tags else None,
            f"Options: {variant_text}" if variant_text else None,
            f"Price: {price_text}" if price_text else None,
            f"Description: {description}" if description else None,
            popularity_text if popularity_text else None,
        ]

        text = ". ".join(filter(None, parts))
        texts.append(text)

    return texts


# ---------------------------------------------------------------------------
# Embedding generation
# ---------------------------------------------------------------------------

def generate_embeddings_in_batches(texts, model_name, batch_size=100):
    logger.info(f"Generating embeddings for {len(texts)} texts…")
    all_embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            response = gemini_client.models.embed_content(model=model_name, contents=batch)
            embeddings = response.embeddings if hasattr(response, "embeddings") else []
            all_embeddings.extend([e.values for e in embeddings])
            logger.info(f"Batch {i // batch_size + 1}/{total_batches} done.")
        except Exception as e:
            logger.error(f"Embedding batch {i // batch_size + 1} failed: {e}")
            all_embeddings.extend([[0.0] * embedding_dim] * len(batch))

    logger.info("Embedding generation complete.")
    embeddings_np = np.array(all_embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings_np)  # cosine similarity via inner product
    return embeddings_np


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("─── Starting product indexing ───")

    # 1. Load existing or init new
    index, old_metadata_list = load_existing_data()
    if index is not None and index.d != embedding_dim:
        logger.warning(f"Dim mismatch ({index.d} vs {embedding_dim}). Forcing full rebuild.")
        index, old_metadata_list = None, []

    old_metadata_map = {p["product_id"]: p for p in old_metadata_list}

    if index is None:
        logger.info("Creating new FAISS index.")
        index = faiss.IndexIDMap(faiss.IndexFlatIP(embedding_dim))

    # 2. Fetch fresh data
    raw_data, collections_map = fetch_product_data()
    if not raw_data:
        logger.info("No data fetched. Aborting.")
        return

    fresh_map = process_and_structure_data(raw_data, collections_map)

    # 3. Diff old vs fresh
    fresh_ids = set(fresh_map.keys())
    old_ids   = set(old_metadata_map.keys())

    new_ids     = fresh_ids - old_ids
    deleted_ids = old_ids   - fresh_ids
    updated_ids = set()

    for pid in fresh_ids & old_ids:
        ft = fresh_map[pid].get("updated_at")
        ot = old_metadata_map[pid].get("updated_at")
        if isinstance(ot, str):
            try:
                ot = datetime.fromisoformat(ot.replace("Z", "+00:00"))
            except ValueError:
                ot = None
        if ft and ot and ft > ot:
            updated_ids.add(pid)

    if not new_ids and not deleted_ids and not updated_ids:
        logger.info("Index is already up-to-date. Nothing to do.")
        return

    logger.info(f"Changes: +{len(new_ids)} new, ~{len(updated_ids)} updated, -{len(deleted_ids)} deleted.")

    # 4. Deletions
    if deleted_ids:
        index.remove_ids(np.array(list(deleted_ids), dtype=np.int64))
        logger.info(f"Removed {len(deleted_ids)} deleted products from index.")

    # 5. Additions + updates
    ids_to_process = new_ids | updated_ids
    if ids_to_process:
        if updated_ids:
            index.remove_ids(np.array(list(updated_ids), dtype=np.int64))
            logger.info(f"Removed {len(updated_ids)} stale vectors for re-indexing.")

        products_to_process = [fresh_map[pid] for pid in ids_to_process]
        texts    = create_embedding_texts(products_to_process)
        vectors  = generate_embeddings_in_batches(texts, embedding_model_name)

        if vectors.size > 0:
            index.add_with_ids(vectors, np.array(list(ids_to_process), dtype=np.int64))
            logger.info(f"Added/updated {len(ids_to_process)} vectors. Index total: {index.ntotal}.")

    # 6. Save
    try:
        faiss.write_index(index, FAISS_INDEX_PATH)
        with open(PRODUCT_METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(list(fresh_map.values()), f, default=str)
        logger.info(f"Saved index ({index.ntotal} vectors) and metadata ({len(fresh_map)} products).")

        import requests
        try:
            requests.post("http://localhost:8000/api/internal/reload-index", timeout=5)
            logger.info("Triggered API hot-reload.")
        except Exception as e:
            logger.warning(f"Hot-reload ping failed (OK if API not running): {e}")

    except Exception as e:
        logger.error(f"Save failed: {e}")

    logger.info("─── Indexing complete ───")


if __name__ == "__main__":
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(PRODUCT_METADATA_PATH) or ".", exist_ok=True)
    main()