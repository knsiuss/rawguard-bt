# Bilingual Annotation Rubric & Operational Definitions (`Byte-JEPA`)

**Version:** 1.0 (Bilingual Scope: Indonesian `id` + English `en`)  
**Task:** Binary detection of Unicode-obfuscated promotional & scam spam in raw YouTube comments  
**Primary Purpose:** Enforce deterministic label boundaries for Hard Negatives and guarantee inter-annotator reliability ($\kappa \ge 0.80$) before labeling begins.

---

## 1. Golden Rule: Strict Text-Only Observability

Annotators **must assign labels solely from the raw UTF-8 string `text_raw`**.

* **Forbidden Context:** Never inspect the commenter's display name, profile avatar, external URLs, reply parent, or video context.
* **Why:** Many YouTube spam bots use gambling/crypto promotional usernames (e.g., `S1TUS_G4C0R_88` or `TEXT_ME_ON_WHATSAPP`) while posting benign comments (e.g., `"Great video bro 🔥"`). Labeling such comments as `1` injects **unobservable label leakage** into a model that only sees `text_raw`.
* **Default Rule:** If promotional or scam intent cannot be objectively inferred from `text_raw` alone, assign **`0`** (or **`DROP`** if the string has no visible textual content).

---

## 2. Binary Class Definitions (`label`)

### Label `1` — Promotional / Scam Spam (Explicit or Implicit)

Comments that directly or covertly promote, recruit for, or redirect users toward **illegal online gambling (IOG)**, **crypto/investment/recovery scams**, **fake creator giveaways**, or **phishing/fraudulent contact funnels**—whether in clean ASCII or obfuscated Unicode:

* **Indonesian (`id`) — Online Gambling (Judol / IOG) Promotion:**
  * *Explicit / Brand Name-Drop:* Mentioning gambling site brand names, numeric codes, RTP/slot patterns, or gambling domains (`"G4s di 𝐀𝐄Я𝐎𝟖𝟖"`, `"pola 5l0t malam ini di X77"`, `"g.a.c.o.r maxwin"`).
  * *Fabricated Win Testimonials (Subtle Framing):* Unnatural financial payout stories embedded with a site/brand name or invitation to replicate (`"Alhamdulillah modal 50rb langsung WD 3jt berkat main di K0K188"`).
  * *Gambling-Context Redirects:* Profile/bio/search redirects paired with gambling cues, brand codes, or payout claims (`"Yang mau jp paus kayak aku, cek profil aja bos"`).
* **English (`en`) — Crypto, Impersonation, Giveaway, Casino & Phishing Scam Bots:**
  * *WhatsApp / Telegram Investment & Recovery Scams:* Fake mentor/advisor praise, staged multi-comment testimonials, or contact-number drops (`"𝐓𝐡𝐚𝐧𝐤 𝐲𝐨𝐮 𝐏𝐫𝐨𝐟. 𝐌𝐚𝐫𝐤 𝐟𝐨𝐫 𝐡𝐞𝐥𝐩𝐢𝐧𝐠 𝐦𝐞 𝐫𝐞𝐜𝐨𝐯𝐞𝐫 $45k, 𝐖𝐡𝐚𝐭𝐬𝐀𝐩𝐩 +1..."`, `"reach out to Coach X on T.e.l.e.g.r.a.m"`).
  * *Fake Giveaway / Creator Impersonation:* Obfuscated claims of winning prizes or direct-messaging a creator/manager (`"𝐂𝐨𝐧𝐠𝐫𝐚𝐭𝐬! 𝐘𝐨𝐮 𝐚𝐫𝐞 𝐬𝐞𝐥𝐞𝐜𝐭𝐞𝐝 𝐭𝐨 𝐰𝐢𝐧, 𝐓𝐞𝐱𝐭 𝐦𝐞 𝐨𝐧 𝐓𝐠"`).
  * *Casino / Crypto Phishing Links & Promo Codes:* Obfuscated promo codes, bonus claims, or phishing domain drops (`"Cla1m 500% b0nus at 𝐁𝐄𝐓𝟕𝟕𝟕"`, `"free 0.5 B​T​C drop at..."`).

### Label `0` — Non-Promotional / Organic Comments (Including Hard Negatives)

All comments that do **not** meet Label `1` criteria, explicitly including two mandatory Hard-Negative diagnostic groups:

* **Clean Organic Comments (`hard_neg_type = none`):** Normal discussion, praise, criticism, questions, jokes, or timestamps.
* **Benign Styled Unicode (`hard_neg_type = benign_unicode`):** Organic non-scam comments written with decorative Unicode fonts (Mathematical Alphanumerics, fullwidth), non-Latin scripts (Arabic, Japanese, Korean, Cyrillic), kaomoji, or dense emojis (`"𝕶𝖊𝖗𝖊𝖓 𝖇𝖆𝖓𝖌𝖊𝖙 𝖊𝖉𝖎𝖙𝖆𝖓𝖓𝖞𝖆 🔥🔥🔥"`, `"𝐓𝐡𝐢𝐬 𝐞𝐝𝐢𝐭 𝐠𝐨𝐞𝐬 𝐬𝐨 𝐡𝐚𝐫𝐝 😭✨"`).
* **Anti-Gambling / Anti-Scam Discourse & Sarcasm (`hard_neg_type = anti_judol` or `anti_scam`):** Warnings, educational commentary, victim testimonies, or sarcasm that mention high-risk keywords (*slot, gacor, maxwin, judol, crypto, WhatsApp, Telegram, scam, giveaway*) **without** promoting or directing users to a fraudulent service:
  * `id`: `"Jangan percaya komen slot gacor, gue udah rungkad 15 juta gara-gara judol"`
  * `en`: `"Please ignore all the fake WhatsApp crypto bot comments below, they are 100% scams"`

---

## 3. Edge-Case Decision Matrix

| Edge Case | Example (`text_raw`) | Decision | Operational Rationale |
| :--- | :--- | :---: | :--- |
| **Empty / pure whitespace / zero-width only** | `""`, `"   "`, `"\u200b\u200c"` | **DROP** | No textual signal for classification or span masking; removed before annotation. |
| **Emoji / symbols only (no letters/digits)** | `"🔥🔥🔥"`, `"😂😂👏"`, `"(╯°□°)╯︵ ┻━┻"` | **`0`** | No promotional payload; trains model to reject non-ASCII shortcuts. |
| **Bare redirect without scam/gambling cues** | `"cek profil kak"`, `"check out my channel!"` | **`0`** | Ambiguous from `text_raw` alone (could be organic creator self-promo or sub4sub). |
| **Redirect + gambling/scam/payout/contact cue** | `"mau wd lancar klik profil"`, `"text my advisor on W.h.a.t.s.A.p.p for 10x ROI"` | **`1`** | Actionable funnel combined with gambling/scam domain markers confirms promotional intent. |
| **Bare gambling brand name-drop (1–2 tokens)** | `"𝐀𝐄Я𝐎𝟖𝟖"`, `"Z3US777"`, `"G A R U D A 8 8"` | **`1`** | Standard search-engine *brand-seeding* tactic in YouTube gambling spam. |
| **Non-target commercial/unrelated spam** | `"jual akun ML murah"`, `"sub4sub permanen"`, `"check out my indie beat"` | **`0`** | Preserves positive-class purity (gambling/scam/phishing promotion vs. non-target). |
| **Organic financial/gaming slang without promo** | `"Nice gameplay bro, gacor banget aim-nya!"`, `"BTC just hit a new high today"` | **`0`** | Keywords (`gacor`, `BTC`) used organically in gaming or market commentary. |
| **Sarcasm quoting a fake/generic brand vs. real funnel** | `"Haha nice try bot slot gacor"` vs. `"Pasti main di 𝐀𝐄Я𝐎𝟖𝟖 ya haha"` | **`0`** (generic critique) / **`1`** (if active brand/funnel seed) | Generic mockery is `anti_judol` (`0`); comments functioning as covert brand-seeding with specific obfuscated brands/contacts are `1`. |

---

## 4. Diagnostic Audit Tags (Evaluation Only — Never Model Inputs)

During validation/test annotation, each labeled record receives metadata tags strictly excluded from model encoders:

* `lang`: `id` | `en` | `mixed`
* `hard_neg_type` (for `label = 0` only): `none` | `benign_unicode` | `anti_judol` | `anti_scam`
* `obfuscation_family` (dominant surface pattern observed in `text_raw`):
  * `clean` — standard ASCII/UTF-8 without evasive distortion
  * `homoglyph` — cross-script lookalikes (Cyrillic/Greek) or decorative/mathematical Unicode fonts
  * `zero_width` — invisible/Bidi/combining-mark injections (`U+200B`, `U+200C`, `U+202E`, Zalgo diacritics)
  * `leetspeak` — numeric/phonetic substitutions (`g4c0r`, `sl0t`, `wh4ts4pp`, `cr7pt0`)
  * `spacing_symbol` — intra-word delimiter/whitespace segmentation (`g.a.c.o.r`, `T e l e g r a m`, `s-l-o-t`)
  * `mixed` — simultaneous combination of two or more families above

---

## 5. Inter-Annotator Reliability Protocol (Cohen's $\kappa$)

1. **Stratified Audit Sample:** Draw **300–500 comments per language** from the locked Test Set + Hard-Negative Suite covering clean spam, obfuscated spam, implicit framing, `benign_unicode`, and `anti_judol` / `anti_scam`.
2. **Blind Dual Annotation:** Two annotators independently label the audit sample using only `text_raw` and this rubric (no access to each other's labels or pre-screener scores).
3. **Acceptance Threshold:** **Cohen's $\kappa \ge 0.80$** per language.
4. **Adjudication & Versioning:** All disagreements are resolved via adjudication; any newly discovered boundary case is appended to Section 3 (incrementing rubric minor version) before scaling annotation.
