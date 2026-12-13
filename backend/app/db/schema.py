"""The MongoDB schema: which collections exist and which indexes they need.

MongoDB does not require you to CREATE TABLE before inserting. A collection
appears the first time you write a document. This file is still the schema,
because it names every collection and the fields the rest of the code relies on.

Think of a collection as a table, and a document as a row that can hold lists
and nested objects directly (SQLite had to store those as JSON text).

users
  user_id        str   public id the app already uses (not Mongo's _id)
  name, email    str
  password_hash  str   never sent back to the frontend
  role           str   customer | admin. Missing means customer.
  skin_type      str   oily | dry | combination | sensitive | normal
  concerns       list  e.g. ["acne", "pores"]
  created_at     str   ISO timestamp

analyses          one face scan
  id             int   same integer the API returns as analysis_id
  user_id, image_path
  concern_vector list of 7 floats
  acne_summary, wrinkle_summary, full_report   objects
  created_at

recommendations   products suggested after a scan
  id, analysis_id, user_id, product_url, product_title, brand, category
  similarity, price, created_at

purchases
  id, user_id, product_url, product_title, price, purchased_at

bag               one document per user+product (unique together)
  id, user_id, product_url, product_title, brand, price, image_url, added_at

liked             same shape as bag, liked_at instead of added_at

product_outcomes  did a product help between two scans
  id, user_id, product_url, analysis_before, analysis_after
  concern_deltas object, outcome str, created_at

products          catalog. The home page and the recommender read this, not discoveries.
  _id is the product URL.
  category_name, rating, price_value, brand, title
  data           full product, including ingredients, evidence_scores, and image_url
  image_url      our own copy, /api/uploads/products/<file>. The home page reads this.
                 The store's image is downloaded once at promotion. A product with no
                 picture is not promoted, so a card never appears empty.
  trending       optional bool. True only after a discovery is promoted.
  trend_why, trend_at, source_store
  Ingredient and review scores are computed once when the product enters, and
  again only if the ingredient text changes. A weekly scrape does not re-run them.

product_review_scores
  _id is the product URL
  data           concern_scores and skin_type_scores

user_feedback
  id, user_id, five integer scores 1-5, open_comment, created_at

addresses         where a parcel goes. The user writes this once.
  id, user_id, name, phone, line1, district, region, created_at

payment_methods   Stripe's token for a card. Never the card number or security code.
  id, user_id, provider          "stripe"
  customer_id, payment_method_id Stripe ids
  brand, last4, exp_month, exp_year
  created_at

user_rules        one document per user. The agent must read this before it spends.
  user_id, budget_hkd
  auto_buy        bool, false until the user turns it on
  stores          list, e.g. ["watsons"]
  created_at

orders            the Ruvisa sale. This is the charge on the user's card.
  id, user_id
  status          pending | paid | ordering | shipped | refunded | failed
  amount          number, currency "HKD"
  payment_method_id, charge_id     charge_id stays empty until Stripe runs
  items           list of {name, store, store_url, unit_price, shipping, quantity}
  ship_to         copy of the address fields at the moment of the order
  created_at

supplier_orders   the shop paying Watsons. Written only after orders.status is paid.
  id, order_id, store, store_url, our_cost, status, store_order_number, created_at

messages          the chat log. One document per turn, so a restart does not erase the conversation.
  id, user_id
  role            user | agent
  text, tools_used
  created_at

offers            today's price for a product the agent has already identified.
  One document per user + product_key + store. The next check replaces the price.
  It does not store the scraped page.
  id, user_id
  product_key     "cerave hydrating cleanser 236ml". Same key means the same product.
                  Built from brand + name + size. A different size is a different key.
                  The agent compares offers only when product_key matches. The store URL does not.
  product_url     catalog link when we have one. Watsons and Shopee URLs differ and are not the match.
  store, price, shipping, total, url, checked_at

agent_tasks       the agent's calendar. It waits, then runs, then either asks the user or writes an order.
  id, user_id
  type            price_watch | reorder_check | compare | trend_watch
  run_at, status  waiting | needs_user | done
  result          short summary of one run, plus the ids of the offers and discoveries it wrote
  created_at

discoveries       something the search found that is not yet a price quote.
  One document per user + kind + url. The next week updates found_at instead of inserting again.
  id, task_id
  user_id         "" when the trend is for everyone. Use "" so the unique index holds.
  kind            trend | better_match | unmatched
  name, store, url
  product_key     filled only when the agent is sure of the brand, name, and size
  product_url     filled when it matches a catalog product
  why             one line, e.g. "trending sunscreen" or "not sure this is the same cleanser"
  found_at
  promoted       bool. True after this find has been copied into products or linked
                 to one that is already there. The home page ignores promoted=false.
  A sure match with a price is written as an offer, not left here.

clinics           HK beauty clinics (seed CSV for January MVP).
  id             str   stable slug e.g. drv_central
  name_en, name_zh, district, address, website, price_tier 1-3, created_at

treatments        canonical in-clinic modality types (hifu, botox, chemical peel, …).
  id             str   equals treatment_key
  treatment_key, name_en, name_zh
  concern_tags   list  maps to scan concerns
  budget_band_hkd  {min, max}
  typical_sessions, downtime_days

clinic_offerings  one row per clinic + treatment_key (specialization lives here).
  id             int
  clinic_id, treatment_key
  price_from_hkd, price_to_hkd
  expertise_score  0-1 manual seed until scraper runs
  evidence_notes, source_url, last_checked_at

clinic_review_scores  aggregated only; no raw review HTML.
  _id or id      clinic_id + treatment_key
  score_0_100, confidence, top_quote_en, top_quote_zh, sources list, scored_at

user_treatment_prefs  optional budget and districts for treatment shelf.
  user_id        unique
  budget_hkd, districts[], avoid_invasive, updated_at

counters          internal. one document per collection that needs integer ids.
"""

# Collection names. Repositories import these so a rename happens in one place.
USERS = "users"
ANALYSES = "analyses"
RECOMMENDATIONS = "recommendations"
PURCHASES = "purchases"
BAG = "bag"
LIKED = "liked"
PRODUCT_OUTCOMES = "product_outcomes"
PRODUCTS = "products"
PRODUCT_REVIEW_SCORES = "product_review_scores"
USER_FEEDBACK = "user_feedback"
ADDRESSES = "addresses"
PAYMENT_METHODS = "payment_methods"
USER_RULES = "user_rules"
ORDERS = "orders"
SUPPLIER_ORDERS = "supplier_orders"
MESSAGES = "messages"
OFFERS = "offers"
AGENT_TASKS = "agent_tasks"
DISCOVERIES = "discoveries"
CLINICS = "clinics"
TREATMENTS = "treatments"
CLINIC_OFFERINGS = "clinic_offerings"
CLINIC_REVIEW_SCORES = "clinic_review_scores"
USER_TREATMENT_PREFS = "user_treatment_prefs"
COUNTERS = "counters"


def ensure_indexes() -> None:
    """Indexes make lookups fast and enforce 'only one bag row per product'."""
    from .client import get_database

    db = get_database()
    db[USERS].create_index("user_id", unique=True)
    db[USERS].create_index("email", unique=True, sparse=True)

    db[ANALYSES].create_index([("user_id", 1), ("created_at", -1)])
    db[ANALYSES].create_index("id", unique=True)

    db[RECOMMENDATIONS].create_index([("user_id", 1), ("created_at", -1)])
    db[PURCHASES].create_index([("user_id", 1), ("purchased_at", -1)])
    db[PRODUCT_OUTCOMES].create_index([("user_id", 1), ("created_at", -1)])
    db[USER_FEEDBACK].create_index([("user_id", 1), ("created_at", -1)])

    db[BAG].create_index([("user_id", 1), ("product_url", 1)], unique=True)
    db[LIKED].create_index([("user_id", 1), ("product_url", 1)], unique=True)

    db[PRODUCTS].create_index("category_name")
    db[PRODUCTS].create_index([("rating", -1)])

    db[ADDRESSES].create_index("user_id")
    db[PAYMENT_METHODS].create_index("user_id")
    db[USER_RULES].create_index("user_id", unique=True)
    db[ORDERS].create_index([("user_id", 1), ("created_at", -1)])
    db[SUPPLIER_ORDERS].create_index("order_id")

    db[MESSAGES].create_index([("user_id", 1), ("created_at", -1)])
    db[OFFERS].create_index(
        [("user_id", 1), ("product_key", 1), ("store", 1)],
        unique=True,
    )
    db[AGENT_TASKS].create_index([("status", 1), ("run_at", 1)])
    db[DISCOVERIES].create_index(
        [("user_id", 1), ("kind", 1), ("url", 1)],
        unique=True,
    )
    db[CLINICS].create_index("id", unique=True)
    db[CLINICS].create_index("district")
    db[TREATMENTS].create_index("treatment_key", unique=True)
    db[CLINIC_OFFERINGS].create_index(
        [("clinic_id", 1), ("treatment_key", 1)],
        unique=True,
    )
    db[CLINIC_OFFERINGS].create_index("treatment_key")
    db[CLINIC_REVIEW_SCORES].create_index(
        [("clinic_id", 1), ("treatment_key", 1)],
        unique=True,
    )
    db[USER_TREATMENT_PREFS].create_index("user_id", unique=True)
