import { useEffect, useRef, useState } from "react";
import { ArrowUp, ChevronLeft, ChevronRight, Heart, RotateCcw, Search, ShoppingBag, Sparkles, User } from "lucide-react";
import * as api from "./api";

const CONCERN_LABELS = {
  acne: "Acne",
  comedonal_acne: "Blackheads",
  pigmentation: "Dark spots",
  acne_scars_texture: "Texture",
  pores: "Pores",
  redness: "Redness",
  wrinkles: "Wrinkles",
};

/** The website is always the store. The phone shell is not used here. */
export function useDesktop() {
  return true;
}

export function money(price) {
  if (price == null || price === "") return "";
  if (typeof price === "number") return `$${price.toFixed(2)}`;
  return String(price);
}

function productTitle(product) {
  return product?.title || product?.product_title || "Product";
}

export function StoreCard({ product, onOpen, onLike, liked, onAddBag, badge }) {
  const [err, setErr] = useState(false);
  const match = Number(product?.similarity);
  const matchLabel = Number.isFinite(match) && match > 0 ? `${Math.min(100, Math.round(match * 100))}% match` : null;
  return (
    <article className="store-card" onClick={() => onOpen(product)}>
      <div className="store-card-media">
        {badge && <span className="store-flag">{badge}</span>}
        {onLike && (
          <button
            className="store-heart"
            aria-label={liked ? "Remove from wishlist" : "Save to wishlist"}
            onClick={(e) => { e.stopPropagation(); onLike(product); }}
          >
            <Heart size={16} fill={liked ? "#860534" : "none"} color={liked ? "#860534" : "#1c1c1c"} />
          </button>
        )}
        {product?.image_url && !err ? (
          <img src={product.image_url} alt="" onError={() => setErr(true)} />
        ) : (
          <span style={{ fontSize: 40 }}>🧴</span>
        )}
      </div>
      <p className="store-card-brand">{product?.brand}</p>
      <p className="store-card-title">{productTitle(product)}</p>
      <div className="store-card-meta">
        <span className="store-card-price">{money(product?.price)}</span>
        <span style={{ color: "#6b6560", fontSize: 12 }}>{matchLabel || (product?.rating ? `★ ${product.rating}` : "")}</span>
      </div>
      {onAddBag && (
        <button className="add-btn" onClick={(e) => { e.stopPropagation(); onAddBag(product); }}>
          Add to basket
        </button>
      )}
    </article>
  );
}

export function StoreHeader({
  screen,
  bagCount,
  wishCount,
  userName,
  signedIn,
  categories,
  onNavigate,
  onShop,
  onLogout,
}) {
  const [q, setQ] = useState("");
  const [menu, setMenu] = useState(false);

  const submit = (e) => {
    e.preventDefault();
    onShop(null, q.trim());
  };

  return (
    <>
      <div className="promo-bar">Skin matched to you · Free delivery on orders over $300</div>
      <header className="store-header">
        <div className="store-header-row">
          <img className="store-logo" src="/ruvisa-logo.png" alt="Ruvisa" onClick={() => onNavigate("home")} />
          <form className="store-search" onSubmit={submit}>
            <Search size={16} color="#6b6560" />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Search skincare, brands, concerns"
              aria-label="Search products"
            />
            <button type="submit">Search</button>
          </form>
          <div className="store-tools">
            <div style={{ position: "relative" }}>
              <button className="store-tool" onClick={() => setMenu((v) => !v)} aria-expanded={menu}>
                <User size={20} />
                {signedIn ? userName.split(" ")[0] : "Account"}
              </button>
              {menu && (
                <div className="account-menu">
                  {signedIn ? (
                    <>
                      <button onClick={() => { setMenu(false); onNavigate("profile"); }}>Settings</button>
                      <button onClick={() => { setMenu(false); onNavigate("orders"); }}>Orders</button>
                      <button onClick={() => { setMenu(false); onNavigate("wishlist"); }}>Wishlist</button>
                      <button onClick={() => { setMenu(false); onLogout(); }}>Sign out</button>
                    </>
                  ) : (
                    <button onClick={() => { setMenu(false); onNavigate("auth"); }}>Sign in</button>
                  )}
                </div>
              )}
            </div>
            <button className="store-tool" onClick={() => onNavigate("wishlist")}>
              <Heart size={20} />
              Wishlist
              {wishCount > 0 && <span className="store-badge">{wishCount}</span>}
            </button>
            <button className="store-tool" onClick={() => onNavigate("bag")}>
              <ShoppingBag size={20} />
              Basket
              {bagCount > 0 && <span className="store-badge">{bagCount}</span>}
            </button>
          </div>
        </div>
        <nav className="store-nav">
          <button className={screen === "shop" ? "active" : ""} onClick={() => onShop(null, "")}>Shop</button>
          {categories.slice(0, 6).map((cat) => (
            <button key={cat} onClick={() => onShop(cat, "")}>{cat}</button>
          ))}
          <button className={screen === "scan" ? "active" : ""} onClick={() => onNavigate("scan")}>Skin scan</button>
          <button className={screen === "recommendations" ? "active" : ""} onClick={() => onNavigate("recommendations")}>Your matches</button>
          <button className={screen === "chat" ? "active" : ""} onClick={() => onNavigate("chat")}>Ask Ruvisa</button>
        </nav>
      </header>
    </>
  );
}

export function StoreFooter({ onNavigate, onShop }) {
  return (
    <footer className="store-footer">
      <div className="footer-grid">
        <div>
          <p style={{ letterSpacing: "0.18em", margin: "0 0 12px", color: "#fdf8ea" }}>RUVISA</p>
          <p>Skincare chosen from your scan, ingredient evidence, and real reviews. Shop it the same way you would anywhere else.</p>
        </div>
        <div>
          <h3>Shop</h3>
          <button onClick={() => onShop(null, "")}>All skincare</button>
          <button onClick={() => onNavigate("recommendations")}>Matched for you</button>
          <button onClick={() => onNavigate("scan")}>Skin scan</button>
        </div>
        <div>
          <h3>Account</h3>
          <button onClick={() => onNavigate("bag")}>Basket</button>
          <button onClick={() => onNavigate("wishlist")}>Wishlist</button>
          <button onClick={() => onNavigate("orders")}>Orders</button>
          <button onClick={() => onNavigate("profile")}>Settings</button>
        </div>
        <div>
          <h3>Help</h3>
          <button onClick={() => onNavigate("chat")}>Ask Ruvisa</button>
          <button onClick={() => onNavigate("profile")}>Feedback</button>
        </div>
      </div>
      <div className="footer-base">© {new Date().getFullYear()} Ruvisa. Checkout on this demo does not charge a card.</div>
    </footer>
  );
}

const BANNERS = [
  {
    id: "sale",
    tone: "",
    kicker: "Black Friday",
    title: "80% off selected skincare",
    body: "The deal rail. Open it and the home shelf switches to this edit.",
    cta: "Shop the deals",
  },
  {
    id: "pdrn",
    tone: "ink",
    kicker: "Trending now",
    title: "Korean skincare, PDRN",
    body: "Repair formulas people are asking for this week.",
    cta: "Shop the trend",
  },
  {
    id: "scan",
    tone: "cream",
    kicker: "After your scan",
    title: "A shelf matched to your skin",
    body: "Reset anytime and the home page returns to those recommendations.",
    cta: "Back to your matches",
  },
];

export function PromoSlider({ onPick }) {
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (paused) return undefined;
    const timer = setInterval(() => setIndex((i) => (i + 1) % BANNERS.length), 4500);
    return () => clearInterval(timer);
  }, [paused]);

  const slide = BANNERS[index];
  return (
    <section
      className="promo-slider"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      <div className={`promo-slide ${slide.tone}`}>
        <div>
          <p className="promo-mark">{slide.kicker}</p>
          <h2>{slide.title}</h2>
          <p className="promo-body">{slide.body}</p>
          <div className="hero-actions">
            <button className={slide.tone === "cream" ? "btn-dark" : "btn-light"} onClick={() => onPick(slide.id)}>
              {slide.cta}
            </button>
          </div>
        </div>
      </div>
      <button className="promo-arrow prev" aria-label="Previous banner" onClick={() => setIndex((i) => (i + BANNERS.length - 1) % BANNERS.length)}>
        <ChevronLeft size={18} />
      </button>
      <button className="promo-arrow next" aria-label="Next banner" onClick={() => setIndex((i) => (i + 1) % BANNERS.length)}>
        <ChevronRight size={18} />
      </button>
      <div className={`promo-dots ${slide.tone === "cream" ? "cream" : ""}`}>
        {BANNERS.map((banner, i) => (
          <button key={banner.id} className={i === index ? "on" : ""} aria-label={banner.kicker} onClick={() => setIndex(i)} />
        ))}
      </div>
    </section>
  );
}

export function AgentDock({ messages, typing, onSend, shelfLabel, onHome, onReset }) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const logRef = useRef(null);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [messages, typing, open]);

  const submit = (event) => {
    event?.preventDefault();
    const text = input.trim();
    if (!text || typing) return;
    setInput("");
    setOpen(true);
    onSend(text);
  };

  return (
    <aside className="agent-dock" aria-label="Ruvisa agent">
      {open && (
        <div ref={logRef} className="agent-log">
          {messages.map((msg, i) => (
            <div key={i} className={`agent-bubble ${msg.role === "user" ? "user" : "assistant"}`}>{msg.text}</div>
          ))}
          {typing && <div className="agent-bubble assistant">Looking through the catalog…</div>}
        </div>
      )}
      <form className="agent-form" onSubmit={submit}>
        <Sparkles size={16} color="#860534" />
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onFocus={() => setOpen(true)}
          placeholder="Ask Ruvisa — a need and a price rearranges home"
          aria-label="Ask Ruvisa"
        />
        <button className="agent-send" type="submit" disabled={typing} aria-label="Send">
          <ArrowUp size={16} />
        </button>
      </form>
      {open && (
        <div className="agent-foot">
          <span>{shelfLabel ? `Home is showing ${shelfLabel}` : "Home is your scan recommendations"}</span>
          <span style={{ display: "flex", gap: 12 }}>
            {shelfLabel && <button type="button" onClick={onReset}>Reset home</button>}
            <button type="button" onClick={onHome}>Home</button>
            <button type="button" onClick={() => setOpen(false)}>Hide</button>
          </span>
        </div>
      )}
    </aside>
  );
}

function hkd(amount) {
  const n = Number(amount);
  if (!Number.isFinite(n)) return "";
  return `HK$${Math.round(n).toLocaleString()}`;
}

export function TreatmentShelf({ treatRecs, budgetHkd, onBudgetChange, refreshing }) {
  const treatments = treatRecs?.treatments || [];
  const [localBudget, setLocalBudget] = useState(budgetHkd ?? 8000);

  useEffect(() => {
    setLocalBudget(budgetHkd ?? 8000);
  }, [budgetHkd]);

  if (!treatRecs && !treatments.length) return null;

  return (
    <section className="section treatment-shelf">
      <div className="section-head">
        <div>
          <h2>Treatments in Hong Kong</h2>
          <p className="treatment-disclaimer">
            {treatRecs?.disclaimer || "Informational only — not medical advice. Confirm with a licensed provider."}
          </p>
        </div>
        <div className="treatment-budget">
          <label htmlFor="treatment-budget-input">Budget (HKD)</label>
          <input
            id="treatment-budget-input"
            type="number"
            min={500}
            step={500}
            value={localBudget}
            onChange={(e) => setLocalBudget(Number(e.target.value) || 0)}
          />
          <button type="button" className="btn-line" disabled={refreshing} onClick={() => onBudgetChange?.(localBudget)}>
            {refreshing ? "Updating…" : "Update"}
          </button>
        </div>
      </div>
      {treatments.length === 0 ? (
        <p style={{ color: "#6b6560" }}>No in-clinic options fit this budget yet. Try raising your budget.</p>
      ) : (
        <div className="treatment-grid">
          {treatments.map((t) => (
            <article key={t.treatment_key} className="treatment-card">
              <header>
                <h3>{t.name_en || t.treatment_key}</h3>
                {t.name_zh && <span className="treatment-zh">{t.name_zh}</span>}
              </header>
              {(t.clinics || []).map((c) => (
                <div key={`${t.treatment_key}-${c.clinic_id}`} className="treatment-clinic">
                  <p className="treatment-clinic-name">
                    {c.clinic_name_en}
                    {c.district ? <span> · {c.district}</span> : null}
                  </p>
                  <p className="treatment-meta">
                    {c.price_from_hkd != null ? `From ${hkd(c.price_from_hkd)}` : "Price on request"}
                    {c.review_score != null ? ` · Review ${c.review_score}/100` : ""}
                  </p>
                  {c.why && <p className="treatment-why">{c.why}</p>}
                  {c.review_quote && <blockquote className="treatment-quote">"{c.review_quote}"</blockquote>}
                  <TreatmentSourceRow c={c} />
                </div>
              ))}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

function TreatmentSourceRow({ c }) {
  const sources = c.review_sources || [];
  const links = [];
  if (c.source_url) links.push({ label: "Clinic", href: c.source_url });
  if (c.website) links.push({ label: "Website", href: c.website });
  if (!links.length && !sources.length) return null;
  return (
    <p className="treatment-sources">
      {sources.length > 0 && <span>Sources: {sources.join(", ")} · </span>}
      {links.map((l) => (
        <a key={l.href} href={l.href} target="_blank" rel="noopener noreferrer">
          {l.label}
        </a>
      ))}
    </p>
  );
}

export function DesktopHome({
  userName,
  skinType,
  overall,
  activeConcerns,
  analysis,
  recs,
  treatRecs,
  treatmentBudget,
  onTreatmentBudgetChange,
  treatmentRefreshing,
  catalog,
  agentShelf,
  onResetShelf,
  onBanner,
  onNavigate,
  onShop,
  onLike,
  likedUrls,
  onAddBag,
}) {
  const categories = Object.keys(recs || {}).filter((k) => k !== "routine" && (recs[k] || []).length);
  const matched = categories.flatMap((cat) => (recs[cat] || []).slice(0, 2).map((p) => ({ ...p, _cat: cat }))).slice(0, 8);
  const routineSteps = ["Cleanser", "Toner", "Serum", "Moisturizer", "Sunscreen"];
  const routineMap = (recs?.routine || []).reduce((acc, row) => {
    if (row?.step && row?.product) acc[row.step] = row.product;
    return acc;
  }, {});

  const usingAgent = Boolean(agentShelf);
  const shelfProducts = usingAgent ? (agentShelf.products || []) : (matched.length ? matched : (catalog || []).slice(0, 12));
  const shelfTitle = usingAgent
    ? agentShelf.label
    : (matched.length ? "Recommended from your scan" : "Shop skincare");

  return (
    <div>
      <PromoSlider onPick={onBanner} />
      <div className="skin-strip">
        {analysis ? (
          <>
            <span style={{ letterSpacing: "0.12em", textTransform: "uppercase", fontSize: 11, color: "#860534" }}>Your skin</span>
            <strong>{overall}/100</strong>
            <span style={{ color: "#6b6560" }}>{userName} · {skinType ? `${skinType} skin` : "Profile"}</span>
            {activeConcerns.slice(0, 3).map(([key, val]) => (
              <span className="chip" key={key}>{CONCERN_LABELS[key] || key} {Math.round(val * 100)}%</span>
            ))}
            <button className="btn-line" style={{ marginLeft: "auto", padding: "8px 14px" }} onClick={() => onNavigate("recommendations")}>Shop matches</button>
          </>
        ) : (
          <>
            <span style={{ color: "#6b6560" }}>No scan yet. Browse freely, or scan so this shelf can follow your skin.</span>
            <button className="btn-dark" style={{ marginLeft: "auto", padding: "8px 14px" }} onClick={() => onNavigate("scan")}>Start skin scan</button>
          </>
        )}
      </div>

      <div className="store-wrap">
        <section className="section" style={{ marginTop: 28 }}>
          <div className="section-head"><h2>Shop by step</h2></div>
          <div className="cat-row">
            {routineSteps.map((step) => (
              <button key={step} className="cat-tile" onClick={() => onShop(step, "")}>{step}</button>
            ))}
            <button className="cat-tile" onClick={() => onNavigate("scan")}>Skin scan</button>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <div>
              <h2>{shelfTitle}</h2>
              {usingAgent && (
                <p style={{ margin: "6px 0 0", color: "#6b6560", fontSize: 13 }}>Arranged from what you asked Ruvisa. Reset returns this shelf to your scan.</p>
              )}
            </div>
            {usingAgent ? (
              <button onClick={onResetShelf} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <RotateCcw size={14} /> Reset home
              </button>
            ) : (
              <button onClick={() => matched.length ? onNavigate("recommendations") : onShop(null, "")}>
                {matched.length ? "View all" : "Shop all"}
              </button>
            )}
          </div>
          {catalog == null && !usingAgent ? (
            <p style={{ color: "#6b6560" }}>Loading the catalog…</p>
          ) : shelfProducts.length > 0 ? (
            <div className="store-grid">
              {shelfProducts.map((p, i) => (
                <StoreCard
                  key={p.product_url || i}
                  product={p}
                  badge={!usingAgent && matched.length && i === 0 ? "Best match" : null}
                  onOpen={(item) => onNavigate("product", item)}
                  onLike={onLike}
                  liked={likedUrls.has(p.product_url)}
                  onAddBag={onAddBag}
                />
              ))}
            </div>
          ) : (
            <p style={{ color: "#6b6560" }}>
              {usingAgent
                ? "Nothing in the catalog matched that need and price. Ask again, or reset to your scan."
                : "The product catalog could not be loaded. Open Shop to try again."}
            </p>
          )}
        </section>

        {analysis && (
          <section className="section">
            <div className="section-head"><h2>Your routine</h2></div>
            <div className="routine">
              {routineSteps.map((step, i) => {
                const matchedProduct = routineMap[step] || (recs?.[step] || [])[0];
                return (
                  <article key={step} onClick={() => matchedProduct && onNavigate("product", matchedProduct)}>
                    <div className="step">Step {i + 1}</div>
                    <h3>{step}</h3>
                    <p>{matchedProduct ? `${matchedProduct.brand} · ${matchedProduct.title}` : "Browse this step"}</p>
                  </article>
                );
              })}
            </div>
          </section>
        )}

        {analysis && treatRecs && (
          <TreatmentShelf
            treatRecs={treatRecs}
            budgetHkd={treatmentBudget}
            onBudgetChange={onTreatmentBudgetChange}
            refreshing={treatmentRefreshing}
          />
        )}
      </div>
    </div>
  );
}

function ordersKey(userId) {
  return `ruvisa_orders_${userId}`;
}

export function readOrders(userId) {
  try { return JSON.parse(localStorage.getItem(ordersKey(userId))) || []; } catch { return []; }
}

function saveOrder(userId, order) {
  const prev = readOrders(userId);
  localStorage.setItem(ordersKey(userId), JSON.stringify([order, ...prev]));
}

function cardBrand(digits) {
  if (digits.startsWith("4")) return "Visa";
  if (digits.startsWith("5")) return "Mastercard";
  if (digits.startsWith("3")) return "Amex";
  return "Card";
}

export function CheckoutScreen({ userId, signedIn, onNavigate, onPaid }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [placing, setPlacing] = useState(false);
  const [order, setOrder] = useState(null);
  const [form, setForm] = useState({
    name: "", phone: "", line1: "", district: "", cardName: "", card: "", expiry: "", cvc: "",
  });

  useEffect(() => {
    if (!signedIn) { setLoading(false); return; }
    api.getBag(userId).then((d) => setItems(d.items || [])).catch(() => {}).finally(() => setLoading(false));
  }, [userId, signedIn]);

  const total = items.reduce((sum, item) => sum + (Number(item.price) || 0), 0);
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));

  const place = async () => {
    const digits = form.card.replace(/\D/g, "");
    const expiryOk = /^(0[1-9]|1[0-2])\/\d{2}$/.test(form.expiry.trim());
    if (!form.name.trim() || !form.line1.trim() || !form.district.trim()) {
      setError("Add a name and delivery address.");
      return;
    }
    if (digits.length < 13 || digits.length > 19 || !expiryOk || form.cvc.replace(/\D/g, "").length < 3) {
      setError("Check the card number, expiry (MM/YY), and security code.");
      return;
    }
    setError("");
    setPlacing(true);
    try {
      for (const item of items) {
        await api.recordPurchase(userId, {
          product_url: item.product_url,
          title: item.product_title,
          price: item.price,
        });
        await api.removeFromBag(userId, item.product_url);
      }
      const placed = {
        id: `RV${Date.now().toString().slice(-8)}`,
        created_at: new Date().toISOString(),
        items: items.map((item) => ({
          title: item.product_title,
          brand: item.brand,
          price: item.price,
          product_url: item.product_url,
        })),
        total,
        ship_to: { name: form.name.trim(), phone: form.phone.trim(), line1: form.line1.trim(), district: form.district.trim() },
        payment: { brand: cardBrand(digits), last4: digits.slice(-4) },
        status: "placed",
      };
      saveOrder(userId, placed);
      setOrder(placed);
      onPaid?.();
    } catch (err) {
      setError(err.message || "Could not place the order.");
    } finally {
      setPlacing(false);
    }
  };

  if (!signedIn) {
    return (
      <div className="empty">
        <h2>Sign in to check out</h2>
        <p>Your basket is saved to your account.</p>
        <button className="btn-dark" onClick={() => onNavigate("auth")}>Sign in</button>
      </div>
    );
  }

  if (order) {
    return (
      <div className="confirm">
        <p className="hero-kicker" style={{ color: "#860534" }}>Order {order.id}</p>
        <h1>Thank you. Your order is placed.</h1>
        <p style={{ color: "#6b6560" }}>
          {order.payment.brand} ending {order.payment.last4} · Deliver to {order.ship_to.line1}, {order.ship_to.district}
        </p>
        <p className="pay-note">This demo records the order in Ruvisa and does not charge the card. Only the last four digits are kept.</p>
        <ul style={{ padding: 0, listStyle: "none" }}>
          {order.items.map((item) => (
            <li key={item.product_url} style={{ padding: "10px 0", borderBottom: "1px solid #ece7df" }}>
              {item.brand} · {item.title} <strong style={{ float: "right" }}>{money(item.price)}</strong>
            </li>
          ))}
        </ul>
        <p className="sum-total">Total {money(total)}</p>
        <button className="btn-dark" onClick={() => onNavigate("home")}>Continue shopping</button>
      </div>
    );
  }

  return (
    <div className="checkout">
      <div>
        <button className="filter-btn" onClick={() => onNavigate("bag")}>← Basket</button>
        <h1>Checkout</h1>
        <h2>Delivery</h2>
        <div className="field"><label>Full name</label><input value={form.name} onChange={set("name")} /></div>
        <div className="field"><label>Phone</label><input value={form.phone} onChange={set("phone")} /></div>
        <div className="field"><label>Address</label><input value={form.line1} onChange={set("line1")} /></div>
        <div className="field"><label>District / city</label><input value={form.district} onChange={set("district")} /></div>
        <h2>Payment</h2>
        <p className="pay-note">Card details stay in this browser session. Ruvisa stores the brand and last four digits with the order, and does not charge the card.</p>
        <div className="field"><label>Name on card</label><input value={form.cardName} onChange={set("cardName")} autoComplete="cc-name" /></div>
        <div className="field"><label>Card number</label><input value={form.card} onChange={set("card")} inputMode="numeric" autoComplete="cc-number" placeholder="•••• •••• •••• ••••" /></div>
        <div className="card-row">
          <div className="field"><label>Expiry</label><input value={form.expiry} onChange={set("expiry")} placeholder="MM/YY" autoComplete="cc-exp" /></div>
          <div className="field"><label>Security code</label><input value={form.cvc} onChange={set("cvc")} inputMode="numeric" autoComplete="cc-csc" /></div>
        </div>
        {error && <p style={{ color: "#9b1c1c" }}>{error}</p>}
        <button className="btn-dark" disabled={placing || loading || items.length === 0} onClick={place}>
          {placing ? "Placing order…" : `Place order · ${money(total)}`}
        </button>
      </div>
      <aside className="summary">
        <h2 style={{ marginTop: 0 }}>Your basket</h2>
        {loading ? <p>Loading…</p> : items.length === 0 ? <p>Your basket is empty.</p> : items.map((item) => (
          <div className="sum-row" key={item.product_url}>
            <span>{item.product_title}</span>
            <span>{money(item.price)}</span>
          </div>
        ))}
        <div className="sum-row"><span>Delivery</span><span>{total >= 300 ? "Free" : "At checkout"}</span></div>
        <div className="sum-row sum-total"><span>Total</span><span>{money(total)}</span></div>
      </aside>
    </div>
  );
}

export function WishlistScreen({ userId, signedIn, onNavigate, onLike, onAddBag, likedUrls }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!signedIn) { setLoading(false); return; }
    api.getLiked(userId).then((d) => setItems(d.items || [])).catch(() => {}).finally(() => setLoading(false));
  }, [userId, signedIn, likedUrls]);

  if (!signedIn) {
    return (
      <div className="empty">
        <h2>Sign in to see your wishlist</h2>
        <button className="btn-dark" onClick={() => onNavigate("auth")}>Sign in</button>
      </div>
    );
  }

  return (
    <div className="store-wrap">
      <div className="section-head"><h2>Wishlist</h2></div>
      {loading ? <p>Loading…</p> : items.length === 0 ? (
        <div className="empty"><h2>Nothing saved yet</h2><button className="btn-dark" onClick={() => onNavigate("shop")}>Browse the shop</button></div>
      ) : (
        <div className="store-grid">
          {items.map((item) => (
            <StoreCard
              key={item.product_url}
              product={{ ...item, title: item.product_title || item.title }}
              onOpen={(p) => onNavigate("product", { ...p, title: p.title || p.product_title })}
              onLike={onLike}
              liked
              onAddBag={onAddBag}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export function OrdersScreen({ userId, signedIn, onNavigate, purchases }) {
  const local = signedIn ? readOrders(userId) : [];
  const past = (purchases || []).map((p) => ({
    id: `past-${p.id}`,
    created_at: p.purchased_at,
    items: [{ title: p.product_title || "Product", price: p.price }],
    total: p.price || 0,
    status: "recorded",
  }));
  const orders = [...local, ...past.filter((p) => !local.some((o) => o.items?.[0]?.title === p.items[0]?.title && o.created_at === p.created_at))];

  if (!signedIn) {
    return <div className="empty"><h2>Sign in to see orders</h2><button className="btn-dark" onClick={() => onNavigate("auth")}>Sign in</button></div>;
  }

  return (
    <div className="store-wrap">
      <h1 className="page-title">Orders</h1>
      {orders.length === 0 ? (
        <div className="empty"><h2>No orders yet</h2><button className="btn-dark" onClick={() => onNavigate("shop")}>Shop skincare</button></div>
      ) : orders.map((o) => (
        <article key={o.id} style={{ borderBottom: "1px solid #ece7df", padding: "16px 0" }}>
          <div className="sum-row">
            <strong>{o.id}</strong>
            <span>{o.created_at ? new Date(o.created_at).toLocaleDateString() : ""}</span>
          </div>
          <p style={{ margin: "6px 0", color: "#6b6560" }}>
            {(o.items || []).map((item) => item.title).join(", ")}
          </p>
          <div className="sum-row"><span style={{ textTransform: "capitalize" }}>{o.status}</span><span>{money(o.total)}</span></div>
        </article>
      ))}
    </div>
  );
}
