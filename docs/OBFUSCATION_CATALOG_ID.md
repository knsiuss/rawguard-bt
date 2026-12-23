# Katalog Obfuskasi Teks Spam Judi Online (Judol) Indonesia
## Keyword, keluarga/subtipe obfuskasi, kombinasi, prevalensi, labelling & augmentasi sintetis

Tanggal riset: 24 Desember 2026 WIB. Semua contoh **sintetis** (dibuat untuk katalog ini dari keyword generik; bukan kutipan komentar spam nyata yang panjang, bukan rekomendasi operator/domain). Bahasa: Indonesia + English technical terms. Status bukti dibedakan tegas: **ID-ya** = terdokumentasi di sumber judol Indonesia; **Global-ya** = terdokumentasi di literatur spam/adversarial/Unicode global; **TIDAK DITEMUKAN** = tidak ditemukan bukti pemakaian di judol Indonesia dalam pencarian ini (bukan bukti tidak pernah terjadi); **Inferensi** = penilaian penulis katalog untuk desain eksperimen.

## Summary

1. **Yang paling terdokumentasi di judol Indonesia bukan 40 subtipe Unicode, melainkan segelintir pola**: homoglyph/Unicode non-standar secara umum, fullwidth, mathematical/decorative Unicode, brand+angka, angka berulang (88/777), kapital berlebihan, karakter aneh, emoji, timestamp palsu, jargon (gacor/wd), modifikasi ejaan, dan penyisipan brand ke komentar yang tampak normal. Paper XGBoost+TF-IDF (10.220 komentar YouTube) menyebut spam judol memakai homoglyph — karakter ASCII+Unicode yang terlihat biasa tetapi kodenya berbeda — dan memakai normalisasi Unicode [S1]. Paper Random Forest hybrid (2.708 komentar) mengekstrak 11 fitur anomali; pola merek-angka adalah prediktor terkuat, diikuti rasio karakter unik, jumlah karakter aneh, persentase kapital [S2]. Ekstensi/detektor judol yang terindeks juga mendaftar decorative Unicode, tanda baca di tengah kata, leet (pola 5L0T/s1tus), homoglyph [S3].
2. **Prevalensi kuantitatif per keluarga obfuskasi di Indonesia: TIDAK DITEMUKAN.** Tidak ada paper/dataset publik yang ditemukan melaporkan, misalnya, "% komentar judol memakai Cyrillic vs spaced vs zero-width vs circled". Yang ada: ukuran dataset, akurasi, feature importance agregat, dan frekuensi keyword di defacement website (bukan komentar). Lihat §4.
3. **Normalisasi menentukan segalanya.** NFKC melipat mathematical alphanumeric, fullwidth, enclosed, superscript/subscript (sebagian) ke ASCII, tetapi **tidak** melipat Cyrillic/Greek homoglyph, small caps, turned/IPA, leet, spaced, vowel-drop, slang. Itu butuh UTS #39 skeleton/confusables, zero-width strip, spaced-collapse, leet-fold, dan kamus slang secara terpisah [S4][S5].
4. **Untuk skripsi CharCNN/JEPA byte-level vs TF-IDF+normalizer vs IndoBERT**: keunggulan byte-level yang masuk akal adalah tidak ada [UNK] dan pola byte UTF-8 yang khas per blok Unicode (mis. mathematical = 4 byte/karakter), tetapi kernel kecil harus menjangkau rentang byte yang lebih panjang untuk kata yang sama; IndoBERT WordPiece berisiko [UNK]/fragmentasi pada Unicode langka; TF-IDF char-ngram + normalizer kuat justru karena normalizer menghapus variasi. Katalog ini memberi slice evaluasi per keluarga agar klaim itu teruji, bukan diasumsikan.
5. **Keyword saja tidak cukup.** Model card Komdigi/AITF (16.650 komentar) secara eksplisit menyatakan gacor/maxwin/WD saja belum cukup untuk label JUDOL tanpa konteks promosi/brand [S6]. Ini kunci hard-negative design.

**Konvensi kesulitan deteksi** di §2: `K`=keyword filter naif, `T`=TF-IDF char-ngram (3–5) + normalizer yang wajar, `B`=IndoBERT raw (tanpa normalisasi khusus), `C`=raw byte CharCNN. Nilai = kesulitan menangkapnya: **R**endah (mudah), **S**edang, **T**inggi (sulit), **ST** sangat tinggi. Ini **inferensi** berbasis mekanisme tokenisasi/normalisasi, bukan hasil eksperimen katalog ini.

---

## Findings

### 1. Keyword inventory: kosakata yang diobfuskasi

Signal strength: **Strong** = hampir selalu judol bila dalam konteks promosi/komentar publik; **Medium** = kuat bila berpasangan; **Weak** = umum, hanya pendukung. FP = false positive.

#### 1.1 Core gambling words

| Keyword | Arti | Signal | FP / hard negative |
|---|---|---|---|
| judi, judol (judi online), perjudian | gambling | Strong (judol), Medium (judi: berita/edukasi/kritik) | "judi" di berita, ceramah, tugas sekolah = mention, bukan promosi |
| slot, slot online | mesin slot | Medium-Strong | slot waktu/jadwal, slot parkir, slot RAM/PCI, slot kosong |
| casino, kasino, live casino | kasino | Strong-Medium | nama tempat/film, "Casino Royale" |
| togel, toto, lotto, lottery, undian | lotre angka | Strong (togel/toto+pasaran) | toto = nama orang/band; undian berhadiah resmi |
| poker, domino, ceme, capsa, baccarat, roulette, blackjack, sicbo, dadu | permainan meja/kartu | Medium | poker face, domino efek/teori, dadu masak (potong dadu) |
| taruhan, betting, bet, pasang, odds, parlay, mix parlay, handicap, over/under | taruhan (olahraga) | Medium (parlay/odds lebih kuat) | bet = "yakin" slang EN; pasang = pasang iklan/badan |
| bandar, agen, agent, bookie | penyelenggara | Medium | bandar = bandara (typo), bandar narkoba/berita kriminal, agen perjalanan |
| situs, website, web, platform, link | situs | Weak | sangat umum |
| daftar, register, login, masuk, join, gabung, main, play, spin | CTA | Weak-Medium | daftar kuliah, login email, main game biasa, spin = putaran/berita |
| member, pemain, player, user id, akun, account | akun | Weak | umum |
| resmi, official, terpercaya, aman, amanah, anti blokir, anti rungkad, pasti, dijamin, terbukti, 100% | klaim kepercayaan/kepastian | Weak sendiri, Medium dalam frasa "situs resmi terpercaya pasti menang" | toko resmi, pasti = kata umum |
| menang, kemenangan, win, winner, cuan, profit, untung, rezeki, hoki, luck, beruntung | hasil | Weak-Medium | menang lomba/game/olahraga |
| kalah, rungkad/rungkat, boncos, rungkat, amblas, ludes, zonk | kalah habis | Medium (rungkad/boncos khas komunitas) | rungkad dipakai slang umum "gagal total" |
| deposit, depo, top up, saldo, modal, bet kecil, receh | setor/modal | Medium (depo kuat) | deposit bank/kos, top up e-wallet/game legal, saldo umum |
| withdraw, wd, cair, pencairan, payout, bayar, dibayar | penarikan | Medium-Strong (wd+cair) | WD = inisial/nama; cair = es mencair, dana cair (bantuan) |
| bonus, freebet, free spin/freespin, cashback, rollingan, rebate, komisi, referral, promo, promosi | insentif | Medium (freebet/rollingan kuat) | bonus pelajaran/gaji, promo toko, cashback e-commerce |
| jackpot, jp, jepe, jekpot, maxwin, mega win, big win, super win | kemenangan besar | Strong (maxwin/jepe), Medium (jackpot) | jackpot metafora, JP = inisial/Jepang |
| gacor, bocor, bocoran, pola, jam gacor, rtp, rtp live, winrate, scatter, petir, wild, multiplier, pengali, tumble, buy spin/buy feature | jargon slot | Strong (gacor/scatter-petir/bocoran pola), Medium (rtp/pola) | gacor = burung berkicau/ramai; pola = pola baju/matematika; petir = cuaca; scatter = grafik scatter plot |
| admin, cs, customer service, live chat, bocoran admin, orang dalam | kontak/otoritas | Weak-Medium | admin grup/sekolah |
| link alternatif, link resmi, anti naw... (anti blokir), mirror, domain baru | akses cadangan | Strong dalam konteks situs+daftar | link alternatif untuk layanan legal yang down |
| prediksi, angka main, bbfs, colok, shio, paito, result, pengeluaran, pasaran, hk/sgp/sdy/macau (togel) | jargon togel | Strong bila berkelompok | prediksi cuaca/bola, result ujian, HK = Hong Kong umum |
| hero, buff, nerf, skin, diamond, top up game, push rank, mabar | **bukan judol** (game) | — hard negative | sering satu video gaming dengan spam judol; jangan jadikan keyword |

Glosarium judol terindeks mendefinisikan scatter sebagai simbol pemicu bonus, depo=deposit, WD=withdraw, gacor=game yang dianggap sering memberi kemenangan, pola=urutan putaran yang diklaim memancing kemenangan, rungkad=kalah habis, bocoran admin=akun mengaku orang dalam [S7]. Defacement study menemukan keyword slot 95,2%, bet 90,5%, gacor 89,1%, toto 58,5%, maxwin 51,0%, togel 48,3%, bandar 42,9%, judi 40,1% dari 453 halaman defaced — konteks website, **bukan** prevalensi komentar [S8].

#### 1.2 Promo/transaksi (frasa yang lebih diskriminatif daripada kata tunggal)
`slot gacor`, `gacor hari ini`, `maxwin x500/x1000`, `scatter hitam`, `petir merah/kuning`, `anti rungkad`, `pasti wd`, `wd berapapun dibayar`, `depo 10rb/25rb`, `depo pulsa tanpa potongan`, `bonus new member 100%`, `freebet tanpa deposit`, `rtp live 98%`, `pola gacor`, `bocoran pola`, `link alternatif resmi`, `daftar sekarang`, `login anti blokir`, `situs terpercaya`, `bandar togel resmi`, `togel online resmi`, `live casino 24 jam`, `cs 24 jam`, `proses wd cepat`, `menang berapapun cair`. Signal frasa: Strong. FP: ulasan/kritik yang mengutip frasa ini untuk melaporkan (mention vs promotion — keputusan labelling harus eksplisit, cf. [S6]).

#### 1.3 Game/provider words
Provider: pragmatic play/pragmatic, pg soft/pocket games soft, habanero, microgaming, netent, play'n go, spribe, joker123/joker gaming (pola nama+angka provider — hati-hati), spadegaming, cq9, jili, fachai, nolimit city, hacksaw. Game: gates of olympus (zeus, kakek zeus, kakek petir), starlight princess (princess), sweet bonanza (bonanza, permen), mahjong ways/mahjong ways 2 (mahjong, naga), fortune tiger/ox/mouse/rabbit (fortune series), lucky neko, wild west gold, the dog house, big bass bonanza, aviator (crash), mines, plinko, dragon tiger, sicbo, mega wheel. Signal: Medium-Strong bila + gacor/pola/depo/brand; Weak-Medium sendiri (orang bisa membahas game-nya, streamer, review). FP: mahjong = permainan tradisional; zeus/kakek = mitologi/keluarga; princess/bonanza/aviator = kata/film umum; pragmatic = kata sifat Inggris.

#### 1.4 Numbers
| Pola | Makna khas | Signal | FP |
|---|---|---|---|
| 777, 77, 888, 88, 99, 999 | keberuntungan/jackpot; 88 = kekayaan ganda dalam homofoni Kanton (8≈fa/makmur), 168 = "sejalan menuju kaya" [S9] | Medium dalam brand, Weak sendiri | tahun, harga, nomor punggung, 88 = "bye" slang chat lama |
| 138, 168, 188, 128, 123, 234, 365, 303, 4d/3d/2d/5d | suffix brand; 4d/3d/2d = format togel (4/3/2 digit) | Medium-Strong (brand+138/168; 4d+togel) | 4D = dimensi/film, 123 = hitungan |
| x500, x1000, x5000, 5000x, perkalian | multiplier/maxwin | Medium-Strong + maxwin/scatter | zoom kamera, matematika |
| 10rb, 25rb, 50rb, 100rb, 1jt, 10jt (nominal depo/wd) | nominal transaksi | Weak-Medium | harga umum |
| 98%, 96.5% (RTP), 100% (bonus/pasti) | klaim RTP/bonus | Medium + rtp | persentase umum |
| timestamp 0:02, 05:27 | menyamar komentar otentik [S2] | Weak (fitur perilaku) | timestamp asli sangat umum di YouTube |

Paper RF: fitur angka berulang contoh 88/777 diasosiasikan keberuntungan; pola merek-angka contoh pola SITUS123 [S2].

#### 1.5 Brand-like pattern (tanpa mendaftar operator nyata)
Pola: `[kata/nama 3–12 huruf][angka 2–4 digit]` menyatu (name88, name138, name777, name4d), atau `[angka][kata]` (88name, 777name), atau CamelCase+angka (NameWin88), kadang + kata judi (slotname88, togelname). Kata dasar sering: nama dewa/hebat, hewan, kota, kata Inggris positif (win, king, royal, mega, super, hoki, cuan, rezeki, dewa, naga, garuda), atau kata acak yang mudah diingat. Signal: **Strong bila** token tak dikenal + suffix 77/88/138/168/777/4d + konteks salam/testimoni/CTA; Medium sendiri. FP serius: username gaming (name88), clan, plat, kode produk, "alexis17"-type handle — paper RF sendiri memuat contoh handle+angka di sampel [S2], dan kriteria benchmark terindeks menyebut nama situs sering kata+77/88/4D [S10]. Jangan label hanya dari regex brand+angka; butuh konteks promosi atau daftar brand terverifikasi yang dirawat terpisah.

#### 1.6 Contact/CTA words
wa/whatsapp (nomor, "wa admin"), telegram/tele, dm, inbox, bio ("link di bio", "cek bio"), profil, pinned comment/komentar tersemat, link di deskripsi, qr/qris, dana/ovo/gopay/shopeepay/pulsa (metode depo), bank (bca/bri/bni/mandiri sebagai metode), "hubungi admin", "chat cs". Signal: Weak sendiri (semua umum), Medium-Strong dalam "link di bio + depo/gacor", "wa admin untuk pola/bocoran". FP: jualan legal, komunitas, pembayaran umum.

#### 1.7 Hard negatives inti (wajib di test set)
slot waktu/jadwal, slot parkir, bonus pelajaran/gaji/tahunan, hero/buff/nerf/skin/diamond/push rank (game), gacor burung, pola baju/pola bilangan, petir & hujan, scatter plot, depo = depot (kereta), wd = inisial, jp = Jepang/inisial, admin grup, daftar kuliah/sekolah, login email, link di bio jualan legal, menang lomba, cair (es/dana bantuan), hoki/cuan slang umum, zeus mitologi, mahjong tradisional, princess/bonanza film, prediksi bola/cuaca, timestamp asli, username name88 gaming, kritik/berita judol (mention), edukasi anti-judol, komentar mengeluh soal spam judol yang menyebut brand (keputusan label: [S10] menghitungnya judol, [S6] menekankan bukti promosi — pilih satu, dokumentasikan).

---

### 2. Keluarga & subtipe obfuskasi

#### 2.1 Mathematical alphanumeric — 13 style
Mekanisme: blok U+1D400–U+1D7FF, styled Latin/Greek/digit; tiap style = 26 kapital + 26 kecil berurutan, digit hanya untuk bold, double-struck, sans, sans-bold, monospace [S11][S12]. Lubang letterlike: script B,E,F,H,I,L,M,R=ℬℰℱℋℐℒℳℛ, e,g,o=ℯℊℴ; fraktur C,H,I,R,Z=ℭℌℑℜℨ; double-struck C,H,N,P,Q,R,Z=ℂℍℕℙℚℝℤ; italic h=ℎ [S12]. Normalisasi: **NFKC melipat ke ASCII** (compatibility decomposition). ID: **ya** (decorative Unicode 𝙎𝙇𝙊𝙏/𝕊𝑳𝕆𝑻 di detektor [S3]; sampel paper RF memuat mathematical bold/script/sans-bold brand [S2] — disebut sebagai pola, bukan dikutip panjang). Global: ya (taxonomy special-character [S13]). Kesulitan: K=T, T=R (setelah NFKC), B=T (WordPiece [UNK]/fragmen), C=S (pola byte 4-byte khas, tapi jarak byte antar huruf besar).

| Style | Kapital A mulai | Kecil a mulai | Digit 0 | slot | gacor | maxwin | judi |
|---|---|---|---|---|---|---|---|
| Bold | U+1D400 | U+1D41A | U+1D7CE | 𝐬𝐥𝐨𝐭 | 𝐠𝐚𝐜𝐨𝐫 | 𝐦𝐚𝐱𝐰𝐢𝐧 | 𝐣𝐮𝐝𝐢 |
| Italic | U+1D434 | U+1D44E | — | 𝑠𝑙𝑜𝑡 | 𝑔𝑎𝑐𝑜𝑟 | 𝑚𝑎𝑥𝑤𝑖𝑛 | 𝑗𝑢𝑑𝑖 |
| Bold italic | U+1D468 | U+1D482 | — | 𝒔𝒍𝒐𝒕 | 𝒈𝒂𝒄𝒐𝒓 | 𝒎𝒂𝒙𝒘𝒊𝒏 | 𝒋𝒖𝒅𝒊 |
| Script | U+1D49C | U+1D4B6 | — | 𝓈𝓁ℴ𝓉 | ℊ𝒶𝒸ℴ𝓇 | 𝓂𝒶𝓍𝓌𝒾𝓃 | 𝒿𝓊𝒹𝒾 |
| Bold script | U+1D4D0 | U+1D4EA | — | 𝓼𝓵𝓸𝓽 | 𝓰𝓪𝓬𝓸𝓻 | 𝓶𝓪𝔁𝔀𝓲𝓷 | 𝓳𝓾𝓭𝓲 |
| Fraktur | U+1D504 | U+1D51E | — | 𝔰𝔩𝔬𝔱 | 𝔤𝔞𝔠𝔬𝔯 | 𝔪𝔞𝔵𝔴𝔦𝔫 | 𝔧𝔲𝔡𝔦 |
| Double-struck | U+1D538 | U+1D552 | U+1D7D8 | 𝕤𝕝𝕠𝕥 | 𝕘𝕒𝕔𝕠𝕣 | 𝕞𝕒𝕩𝕨𝕚𝕟 | 𝕛𝕦𝕕𝕚 |
| Bold fraktur | U+1D56C | U+1D586 | — | 𝖘𝖑𝖔𝖙 | 𝖌𝖆𝖈𝖔𝖗 | 𝖒𝖆𝖝𝖜𝖎𝖓 | 𝖏𝖚𝖉𝖎 |
| Sans | U+1D5A0 | U+1D5BA | U+1D7E2 | 𝗌𝗅𝗈𝗍 | 𝗀𝖺𝖼𝗈𝗋 | 𝗆𝖺𝗑𝗐𝗂𝗇 | 𝗃𝗎𝖽𝗂 |
| Sans bold | U+1D5D4 | U+1D5EE | U+1D7EC | 𝘀𝗹𝗼𝘁 | 𝗴𝗮𝗰𝗼𝗿 | 𝗺𝐚𝐱𝐰𝐢𝐧 | 𝗷𝘂𝗱𝗶 |
| Sans italic | U+1D608 | U+1D622 | — | 𝘴𝘭𝘰𝘵 | 𝘨𝘢𝘤𝘰𝘳 | 𝘮𝘢𝘹𝘸𝘪𝘯 | 𝘫𝘶𝘥𝘪 |
| Sans bold italic | U+1D63C | U+1D656 | — | 𝙨𝙡𝙤𝙩 | 𝙜𝙖𝙘𝙤𝙧 | 𝙢𝙖𝙭𝙬𝙞𝙣 | 𝙟𝙪𝙙𝙞 |
| Monospace | U+1D670 | U+1D68A | U+1D7F6 | 𝚜𝚕𝚘𝚝 | 𝚐𝚊𝚌𝚘𝚛 | 𝚖𝚊𝚡𝚠𝚒𝚗 | 𝚓𝚞𝚍𝚒 |

Subtipe campuran style per huruf (sangat khas spam): 𝕊𝑳𝕆𝑻, 𝐠𝐚𝐜𝐨𝐫88, 𝗦𝗟𝗢𝗧 𝗚𝗔𝗖𝗢𝗥, brand math + angka ASCII (name𝟴𝟴 vs name88). Augmentasi harus mencakup style tunggal dan campur 2–3 style.

#### 2.2 Fullwidth, halfwidth, enclosed
| Subtipe | Range | Contoh sintetis | NFKC? | ID? | K/T/B/C |
|---|---|---|---|---|---|
| Fullwidth Latin/digit | U+FF21–FF3A, FF41–FF5A, FF10–FF19; ASCII penuh FF01–FF5E, offset 0xFEE0 [S14] | ｓｌｏｔ, ＧＡＣＯＲ, ｍａｘｗｉｎ８８, ｊｕｄｉ | Ya → ASCII | **Ya** (fitur mengandung_font_aneh fullwidth [S2]) | T/R/T/S |
| Halfwidth | FF61–FF9F katakana, FFA0–FFDC Hangul jamo, FFE8–FFEE simbol [S14]; **tidak ada halfwidth Latin** (Latin biasa adalah halfwidth-nya) | ｽﾛｯﾄ (katakana, bukan slot), simbol ￨￩ | Ya (katakana→full) | TIDAK DITEMUKAN untuk Latin | S/R/S/S |
| Circled | Kapital 24B6–24CF, kecil 24D0–24E9, digit 2460–2468+24EA [S15] | ⓢⓛⓞⓣ, ⒼⒶⒸⓄⓇ, ⓜⓐⓧⓦⓘⓝ | Ya (①→1 dst.) | TIDAK DITEMUKAN spesifik; global fancy-text ya | T/R/T/S |
| Negative circled | 1F150–1F169 kapital saja [S15] | 🅢🅛🅞🅣, 🅖🅐🅒🅞🅡 | Sebagian/ya di banyak implementasi — uji | TIDAK DITEMUKAN | T/R–S/T/S |
| Squared | 1F130–1F149 kapital [S15] | 🅂🄻🄾🅃, 🄶🄰🄲🄾🅁 | Uji per implementasi | TIDAK DITEMUKAN | T/S/T/S |
| Negative squared | 1F170–1F189 kapital [S15] | 🆂🅻🅾🆃, 🅶🅰🅲🅾🆁, 🅼🅰🆇🆆🅸🅽 | Uji | TIDAK DITEMUKAN | T/S/T/S |
| Parenthesized | kecil 249C–24B5, kapital 1F110–1F129, digit 2474–2487 [S15] | ⒮⒧⒪⒯, ⒢⒜⒞⒪⒭ | Ya | TIDAK DITEMUKAN | T/R/T/S |
| Regional indicator | 1F1E6–1F1FF; dua berurutan membentuk flag [S15] | 🇸🇱🇴🇹 (sering jadi flag, rusak), dipisah ZWSP: 🇸🇱🇴🇹 | Tidak reliably | TIDAK DITEMUKAN; secara visual cacat untuk kata | T/S/T/S |
| Enclosed supplement lain | 1F100–1F1FF (parenthesized kapital, squared, negative, RI) [S15]; dingbat negative circled digit 2776–277E | ❽❽, 🄿🄾🄻🄰 | Sebagian | TIDAK DITEMUKAN | T/S/T/S |
| Keycap sequence | digit/#/* + U+FE0F + U+20E3 | 8️⃣8️⃣, 7️⃣7️⃣7️⃣ | Tidak (perlu strip VS+20E3) | Inferensi (emoji angka); global ya | T/S/S/S |

Catatan: squared/negative hanya kapital, jadi case hilang; augmentasi jangan mengarang lowercase-nya.

#### 2.3 Small caps, modifier, superscript/subscript, turned, IPA
Small caps bukan satu blok: IPA Extensions (ʙɢʜɪʟɴʀʏ), Phonetic Extensions (ᴀᴄᴅᴇᴊᴋᴍᴏᴘᴛᴜᴠᴡᴢ), Latin Extended-D (ꜰꜱꞯ); tidak ada small-cap X; **NFKC tidak melipatnya**, sedangkan superscript/subscript terlipat [S16]. Superscript: modifier letters 02B0–02E3, 1D2C–1DBF, digit 2070–207F (+¹²³); q baru U+107A5. Subscript: hanya 17 huruf a e h i j k l m n o p r s t u v x + digit 2080–2089 [S16]. Turned/IPA: ɐ0250, ǝ01DD, ə0259, ɥ0265, ɯ026F, ɹ0279, ʇ0287, ʌ028C, ʍ028D, ʎ028E, ʞ029E, ᴉ1D09; kapital pinjaman Lisu/letterlike ∀Ⅎ⅁⅄ [S17].

| Subtipe | Contoh | Normalisasi | ID? | K/T/B/C |
|---|---|---|---|---|
| Small caps | ꜱʟᴏᴛ, ɢᴀᴄᴏʀ, ᴍᴀxᴡɪɴ (x tetap), ᴊᴜᴅɪ | Tabel manual/confusables; NFKC tidak | TIDAK DITEMUKAN spesifik; global fancy ya | T/S/T/S |
| Superscript/modifier | ˢˡᵒᵗ, ᵍᵃᶜᵒʳ, ᵐᵃˣʷⁱⁿ, ʲᵘᵈⁱ, ˣ⁵⁰⁰ | NFKC sebagian besar | TIDAK DITEMUKAN | T/R/T/S |
| Subscript | ₛₗₒₜ, gₐcₒᵣ (g,c tak ada), ₘₐₓwᵢₙ | NFKC yang ada; sisanya manual | TIDAK DITEMUKAN | T/S/T/S |
| Turned (tanpa reverse) | slᴑt, gɐcor | Tabel manual | TIDAK DITEMUKAN | T/S/T/T |
| Upside-down (turned+reverse) | ʇoʅꙅ, ɹoɔɐƃ, uᴉʍxɐɯ | Reverse+tabel | TIDAK DITEMUKAN | T/T/T/T |
| IPA lookalike | ɢɑcɔr (ɑ0251, ɔ0254), ʃlot (ʃ0283≈s) | Confusables/tabel | TIDAK DITEMUKAN | T/S/T/S |
| Latin Extended diacritic-letter | şłøţ, ğäçör, mąxwįn, jůdi (ş015F ł0142 ø00F8 ţ0163) | NFD+strip diacritic sebagian; ł/ø tidak terurai | Inferensi/global | T/S/S/S |

#### 2.4 Cross-script homoglyphs per skrip (tabel per huruf)
Prinsip: confusables.txt UTS #39 memetakan karakter ke prototype; skeleton = NFD → buang Default_Ignorable → ganti prototype → NFD [S4]. **NFKC tidak mengubah Cyrillic/Greek** [S5]. Tabel di bawah = kandidat confusable yang lazim; glyph persis bergantung font — untuk produksi, generate dari confusables.txt versi yang dipin, jangan hardcode dari tabel ini saja. Huruf yang tidak tercantum = tidak ada lookalike meyakinkan di skrip itu (spammer mencampur Latin untuk sisanya — justru pola mixed-script itu sinyalnya).

**Cyrillic** (paling berbahaya, lowercase lengkap sebagian): a=а U+0430, c=с 0441, d=ԁ 0501, e=е 0435, h=һ 04BB, i=і 0456, j=ј 0458, o=о 043E, p=р 0440, s=ѕ 0455, x=х 0445, y=у 0443, k≈к 043A (kecil, beda), m≈м 043C, n≈п 043F (terbalik visual), t≈т 0442, b≈в 0432 (≈B), r≈г 0433. Kapital: A=А0410 B=В0412 C=С0421 E=Е0415 H=Н041D K=К041A M=М041C O=О041E P=Р0420 T=Т0422 X=Х0425 Y≈У0423. Contoh: slоt (о Cyrillic), gаcоr, mаxwin, judi→јudi, ѕlоt. ID: **ya secara umum** (homoglyph [S1][S3]); skrip spesifik TIDAK DITEMUKAN dirinci. K=T,T=S (skeleton→R),B=T,C=S.

**Greek**: kapital A=Α0391 B=Β0392 E=Ε0395 H=Η0397 I=Ι0399 K=Κ039A M=Μ039C N=Ν039D O=Ο039F P=Ρ03A1 T=Τ03A4 X=Χ03A7 Z=Ζ0396; kecil o=ο03BF, c≈ϲ03F2 (lunate sigma), v=ν03BD, u≈υ03C5, p≈ρ03C1, x=χ03C7, a≈α03B1 (beda), e≈ε03B5, i=ι03B9, k=κ03BA, t=τ03C4, y≈γ03B3, w≈ω03C9. Contoh: slοt, gαcοr, mαxwin. ID spesifik: TIDAK DITEMUKAN. K=T,T=S,B=T,C=S.

**Armenian**: o=օ U+0585, O=Օ 0555, u≈ս 057D, n≈ո 0578, a≈ա 0561 (beda), g≈ց 0581, s≈տ 057F, p≈ռ 057C, x≈խ 056D. Contoh: slօt, gacօr. Font-dependent kuat. ID: TIDAK DITEMUKAN.

**Cherokee** (kapital-lookalike): C=Ꮯ U+13E0, D=Ꭰ 13A0, E≈Ꭼ 13BC, H≈Ꮋ 13BB, L=Ꮮ 13DE, M≈Ꮇ 13B7, T=Ꭲ 13A2, V=Ꮩ 13D9, W=Ꮤ 13D4, Z=Ꮓ 13C3, A≈Ꭺ 13AA, B≈Ꮟ 13CF, G≈Ꮐ 13C0, I≈Ꭵ 13A5, J≈Ꮣ 13D3, K≈Ꮶ 13E6, N≈Ꮑ 13C1, O≈Ꮎ 13BE, P≈Ꮲ 13E2, R≈Ꮢ 13D2, S≈Ꮪ 13DA, X≈Ꮡ 13D1, Y≈Ꭹ 13A9 [S18 menyebut Ꮯ/Ꭰ/Ꭼ]. Contoh: ᏚᏞᎾᎢ-like (perlu verifikasi font). ID: TIDAK DITEMUKAN.

**Coptic**: o=ⲟ U+2C9F, O=Ⲟ 2C9E, c=ⲥ 2CA5, p=ⲣ 2CA3, x=ⲭ 2CAD, a=ⲁ 2C81, e=ⲉ 2C89, i=ⲓ 2C93, k=ⲕ 2C95, m=ⲙ 2C99, n=ⲛ 2C9B, t=ⲧ 2CA7, y=ⲩ 2CA9, b=ⲃ 2C83, h=ⲏ 2C8F. Contoh: ⲥⲗⲟⲧ-like (l≈ⲗ2C97). ID: TIDAK DITEMUKAN.

**Deseret** (U+10400–1044F): huruf kapital/kecil mirip Latin sebagian (𐐰𐐪𐐬≈O/o), jarang didukung font. **Lisu** (U+A4D0–A4FF): ꓡ=A4E1 L, ꓳ=A4F3 O, ꓭ=A4ED (turned B), ꓷ=A4F7, ꓘ=A4D8, ꓤ=A4E4 [S17]. **Vai** (U+A500–A63F): ꕉꔪꕯ-lookalike sporadis, font support buruk. Untuk ketiganya: ID TIDAK DITEMUKAN, global confusables ya, kesulitan T/S/T/S, dan risiko tofu (kotak) membuat spammer rasional menghindarinya — augmentasi bobot rendah, jangan samakan prevalensinya dengan Cyrillic/math.

**Fullwidth Latin** = §2.2 (NFKC). **Mathematical** = §2.1 (NFKC). **Letterlike symbols** (U+2100–214F): ℯ U+212F e, ℊ 210A g, ℴ 2134 o, ℓ 2113 l, ℮ 212E, K 212A K, Å 212B Å/A, Ω 2126≈Ω/O. Contoh: sℓot, ℊacor, jℯpℯ. NFKC: sebagian (K→K, Ω→Ω), ℯ/ℊ/ℴ/ℓ umumnya **tidak** ke ASCII — uji. ID spesifik TIDAK DITEMUKAN.

**Digit homoglyph**: 0≈O/o/Ο/О/օ, 1≈l/I/Ι/І/Ӏ U+04C0/04CF, 5≈S, 8≈B, 2≈Z, 6≈G/b, 9≈g/q. Ini jembatan leet↔brand (name8B, sl0t).

#### 2.5 Invisible / format characters
Mekanisme: sisip di antara setiap huruf, hanya di dalam keyword, atau mengapit brand; visual sama, byte/token berbeda; zero-width membatalkan exact match [S19]. ATN: insertion zero-width menurunkan akurasi hate-speech model ke <15% dalam eksperimen mereka [S20] (global, bukan judol).

| Karakter | Codepoint | Catatan | Strip? |
|---|---|---|---|
| Zero Width Space ZWSP | U+200B | break opportunity | Ya |
| Zero Width Non-Joiner ZWNJ | U+200C | anti-joining; sah di Persia/Indic | Ya (hati-hati bahasa lain) |
| Zero Width Joiner ZWJ | U+200D | emoji sequence sah | Ya di dalam kata Latin; jangan rusak emoji |
| Word Joiner WJ | U+2060 | anti line-break | Ya |
| BOM / ZWNBSP | U+FEFF | di tengah teks = invisible | Ya |
| Soft Hyphen SHY | U+00AD | hyphen hanya bila wrap | Ya |
| Variation Selectors | U+FE00–FE0F, U+E0100–E01EF | FE0F sah sesudah emoji; 256 VS bisa encode byte [S21] | Ya kecuali FE0E/FE0F sesudah emoji |
| Tag characters | U+E0000–E007F (E0020–E007E mirror ASCII) | ASCII smuggling, invisible total [S21] | Ya, flag |
| Bidi marks | U+200E LRM, 200F RLM, 061C ALM | arah | Ya/flag |
| Bidi embeddings/overrides | U+202A–202E (202E RLO) | reorder visual (Trojan Source) | Ya/flag |
| Bidi isolates | U+2066–2069 | isolate arah | Ya/flag |
| Interlinear annotation | U+FFF9–FFFB | anchor/separator/terminator | Ya |
| Mongolian Vowel Separator | U+180E | dulu Cf, kini Mn; VS Mongolian 180B–180D,180F | Ya dalam Latin |
| Hangul filler | U+3164, U+FFA0 halfwidth filler, jamo filler U+115F/1160 | tampak kosong tapi lebar | Ya |
| Braille Pattern Blank | U+2800 | bukan whitespace (So), lebar 1 sel [S19] | Ya |
| Object Replacement / specials | U+FFFC, U+FFFD | pengganti objek | Flag |
| Control C0/C1 | U+0000–001F, 007F–009F (tab/LF sah) | null dll. | Ya kecuali \t\n |
| Combining grapheme joiner | U+034F | invisible combining | Ya |
| Invisible operators | U+2061–2064 (function application, invisible times/separator/plus) | matematika | Ya |

Contoh sintetis (ditulis dengan penanda ⟨ZWSP⟩ karena tak terlihat): s⟨ZWSP⟩l⟨ZWSP⟩o⟨ZWSP⟩t, ga⟨ZWNJ⟩cor, max⟨WJ⟩win, ⟨BOM⟩judi, brand⟨ZWSP⟩88. Posisi: (a) antar semua huruf, (b) satu sisipan di tengah keyword (sl⟨ZWSP⟩ot — paling hemat, paling mungkin), (c) mengapit brand, (d) di dalam URL/domain. ID: TIDAK DITEMUKAN spesifik (tidak ada paper judol yang mengukur zero-width); global: ya kuat. Normalisasi: zero-width strip + Default_Ignorable removal (skeleton). K=T, T=R sesudah strip (tanpa strip S), B=T (token pecah/[UNK]), C=S (byte khas E2 80 8B dll. mudah dipelajari bila ada di training, rapuh bila tidak).

#### 2.6 Combining marks
Blok utama U+0300–036F (112 mark); mark menempel ke base sebelumnya, bisa stacking tanpa batas Unicode [S22].

| Subtipe | Codepoint | Contoh | Normalisasi |
|---|---|---|---|
| Strike overlay | 0335 short, 0336 long | s̶l̶o̶t̶, g̶a̶c̶o̶r̶ | Strip Mn sesudah NFD |
| Slash overlay | 0337 short, 0338 long | s̸l̸o̸t̸, m̸a̸x̸w̸i̸n̸ | Strip Mn |
| Tilde overlay | 0334 | s̴l̴o̴t̴ | Strip Mn |
| Underline | 0332 low line, 0333 double | s̲l̲o̲t̲, j̲u̲d̲i̲ | Strip Mn |
| Overline | 0305, 033F double | s̅l̅o̅t̅ | Strip Mn |
| Diacritic above | 0300 grave, 0301 acute, 0302 circumflex, 0303 tilde, 0304 macron, 0306 breve, 0307 dot, 0308 diaeresis, 030A ring, 030B double acute, 030C caron, 0311 inverted breve | ślöt, gäcör, mäxwïn, júdí | NFD+strip; NFC membentuk huruf beraksen |
| Diacritic below | 0323 dot below, 0324 diaeresis below, 0327 cedilla, 0328 ogonek, 0331 macron below, 0329 vertical line below | ṣḷọṭ, gạcọṛ | NFD+strip |
| Enclosing | 20DD circle, 20DE square, 20DF diamond, 20E3 keycap, 20E4 triangle | s⃝l⃝o⃝t⃝, 8⃣8⃣ | Strip Me |
| Zalgo stacking | banyak mark 0300–036F di atas/tengah/bawah | s̵̢l̴̡o̷̢t̶̡ (ringan), versi berat tak terbaca | Strip Mn/Me; cap run |

ID: TIDAK DITEMUKAN spesifik. Global fancy/Zalgo ya. K=T, T=R sesudah strip, B=T, C=S (panjang byte meledak; truncasi byte bisa memotong keyword). Intensitas augmentasi: 1 mark/huruf (realistis) vs 3–10 (Zalgo, bobot rendah untuk judol karena mengurangi keterbacaan promosi).

#### 2.7 Spacing & separator
| Subtipe | Contoh | Normalisasi | ID? |
|---|---|---|---|
| Spaced single | s l o t, g a c o r, m a x w i n | Spaced-collapse: gabung run huruf tunggal | Global ya; ID inferensi (detektor menyebut tanda baca tengah kata [S3]) |
| Spaced double/triple | s  l  o  t | Collapse whitespace dulu | TIDAK DITEMUKAN |
| Unicode whitespace antar huruf | s NBSP l, s U+2009 thin l, s U+200A hair l, s U+3000 ideographic l | Map Zs→space lalu collapse | TIDAK DITEMUKAN spesifik |
| Dotted | s.l.o.t, j.u.d.i, g.a.c.o.r | Hapus . antar huruf | **Ya** (J.u.d.i di detektor [S3]) |
| Dashed/underscored | s-l-o-t, s_l_o_t, g_a_c_o_r | Hapus -/_ antar huruf | Inferensi |
| Slashed/backslash/pipe | s/l/o/t, s\l\o\t, s\|l\|o\|t | Hapus separator | Inferensi/global |
| Starred/hash/plus/equals | s*l*o*t, s#l#o#t, g+a+c+o+r | Hapus separator | Global |
| Bracketed per huruf | [s][l][o][t], (g)(a)(c)(o)(r), {j}{u}{d}{i} | Strip bracket | Global fancy |
| Quoted/apostrophe | s'l'o't, "slot", 'gacor' | Strip quote | Inferensi |
| Emoji/punct antar huruf | §2.8/2.11 | Strip | Global ATN insertion [S20] |
| Tab/newline antar huruf | s\tl\to\tt, s\nl\no\nt | Whitespace collapse | TIDAK DITEMUKAN |

Whitespace Unicode (Zs): U+0020 space, 00A0 NBSP, 1680 ogham, 2000 en quad, 2001 em quad, 2002 en, 2003 em, 2004 three-per-em, 2005 four-per-em, 2006 six-per-em, 2007 figure, 2008 punctuation, 2009 thin, 200A hair, 202F narrow NBSP, 205F medium math, 3000 ideographic [S23]. NFKC melipat kebanyakan Zs ke space (NBSP/ideographic ya). K=T untuk semua spaced/separator, T=R–S (char-ngram masih melihat fragmen; collapse membuatnya R), B=T, C=S (pola reguler mudah dipelajari).

#### 2.8 Structural
| Subtipe | Mekanisme & contoh | Normalisasi | ID? | K/T/B/C |
|---|---|---|---|---|
| Transposition adjacent swap | slot→solt/lsot, gacor→gaocr, maxwin→mxawin, judi→jdui | Edit-distance/fuzzy; tidak ada normalisasi eksak | Inferensi; DeepWordBug swap global | T/S/S/S |
| Repetition doubling/tripling | slooott, gacooor, maxwinnn, judiii, gacorr | Collapse repeat ≥3→1 atau ≥2→1 (hati-hati kata sah berhuruf ganda) | Slang ID ya (gacorr/maxwinn bentuk gaul); ukurannya TIDAK DITEMUKAN | T/S/S/R–S |
| Vowel dropping | slot→slt, gacor→gcr, maxwin→mxwn, judi→jdi, deposit→dpst | Consonant-skeleton match | Global algospeak (fck/btch [S24]); ID inferensi | T/S/T/S |
| Consonant skeleton/abbrev | jdl, slt gcr, mxwn, jp, wd, depo, rtp, cs, dm, wa | Kamus singkatan | **Ya** untuk jp/wd/depo/rtp/cs/dm/wa sebagai jargon | T/S/S/S |
| Abbreviation/truncation | depo, promo, info, link alt, max, scatter→scater | Kamus | Ya (depo) | T/S/S/S |
| Concatenation | slotgacor, maxwinx500, judionline, linkalternatif, daftarlogin | Word segmentation / char-ngram | Inferensi kuat (hashtag/brand) | T/R–S/S/S |
| CamelCase concatenation | SlotGacor, MaxWin, LinkAlternatif, DaftarSekarang | Split CamelCase | Inferensi | T/R/S/R |
| Line-break fragmentation | slo\nt, ga\ncor, brand di baris sendiri, huruf per baris | Hapus newline dalam kata | TIDAK DITEMUKAN | T/S/T/S |
| Emoji-between-letters | s🎰l🎰o🎰t, g🔥a🔥c🔥o🔥r | Strip emoji lalu collapse | Global insertion [S20]; ID TIDAK DITEMUKAN spesifik | T/S/T/S |
| Punctuation-between | §2.7 | Strip separator | Ya (dotted) | T/R/T/S |
| Insertion huruf acak | sxlot, gaxcor, maxwwin, juudi | Edit distance | Inferensi | T/S/S/S |
| Deletion huruf | sot, gaor, maxin, jui | Edit distance | Inferensi | T/S/S/S |
| Duplikasi kata/frasa | gacor gacor gacor, slot slot slot | Dedup token (fitur repetisi) | Inferensi (spam umum) | R/R/R/R |

#### 2.9 Leetspeak — tabel a–z & intensitas
Tidak ada standar tunggal; inti stabil: a=4, e=3, i=1, o=0, s=5, t=7; perluasan b=8, g=6/9, z=2, l=1; simbol a=@, i=!, s=$, t=+, h=# [S25][S26].

| a | b | c | d | e | f | g | h | i | j | k | l | m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 @ | 8 \|3 | ( < | \|) | 3 € | \|= ph | 6 9 | # \|-\| | 1 ! \| | _\| | \|< | 1 \| | \|\/\| |
| **n** | **o** | **p** | **q** | **r** | **s** | **t** | **u** | **v** | **w** | **x** | **y** | **z** |
| \|\| | 0 () | \|> | 9 (,) | \|2 | 5 $ | 7 + | \|_\| | \/ | \/\/ | >< | `/ | 2 |

Intensitas: **Light** (1 huruf, biasanya vokal): sl0t, gac0r, m4xwin, jud1, situs→s1tus. **Medium** (vokal+konsonan inti): 5l0t, g4c0r, m4xw1n, jud1 0nl1n3. **Heavy** (hampir semua + simbol): 5£0†-like, 64c0r, m@xw!n, $l0t g@c0r. ID: **ya** (5L0T, s1tus di detektor [S3]; brand dengan 0 mengganti O di benchmark [S10]). Normalisasi: leet-fold kontekstual (hanya di token alfanumerik campuran; jangan ubah 88/138/500 menjadi huruf). Ambiguitas 1=i/l, 0=o, 5=s, 8=b/g. K=T, T=R–S sesudah fold, B=S–T, C=R–S (byte ASCII, pola dekat kata asli).

#### 2.10 Symbol substitution & censored-star
Simbol: $=s, @=a, *=vokal/hilang, #=h, %=o, +=t, ==e, !=i, €=e, £=L, ¥=y, ¢=c, §=s, ©=c, ®=r, ™, †=t, ‡, ß=b, ø=o, đ=d, ł=l. Contoh: $lot, g@cor, m@xwin, jud!, $itus, gac*r. Censored-star: sl*t, s**t, g*c*r, j*di, maxw*n, j**i online; juga sl0t-style masking dan grawlix #$@%. Profanity literature: masked f**k, symbol f@#k, spacing f u c k [S27]; asterisk mengganti vokal menjaga keterbacaan [S24]. ID: TIDAK DITEMUKAN spesifik untuk censored-star judol; inferensi masuk akal karena filter kata. Normalisasi: symbol-fold + wildcard match (`*` = satu huruf apa pun). K=T, T=S, B=S, C=S.

#### 2.11 Emoji substitution & stuffing
| Emoji | Codepoint | Mengganti/menandai | Contoh sintetis |
|---|---|---|---|
| 🎰 slot machine | U+1F3B0 | slot/jackpot [S28] | 🎰 gacor, s🎰lot |
| 🎲 game die, ⚀–⚅ | 1F3B2, 2680–2685 | dadu/chance/togel | 🎲 prediksi |
| 🃏 joker, ♠♥♦♣, 🎴 | 1F0CF, 2660/2665/2666/2663 | poker/kartu/wild | 🃏 poker |
| 💰💵💸🤑🧧🪙 | 1F4B0,1F4B5,1F4B8,1F911,1F9E7,1FA99 | uang/menang/cair/wd | wd 💰 cair |
| 🔥⚡🌟⭐✨💎👑🏆🎯🚀 | 1F525,26A1,1F31F,2B50,2728,1F48E,1F451,1F3C6,1F3AF,1F680 | gacor/petir/scatter/maxwin/hot | ⚡ petir, 🔥 gacor |
| 🍒🍋7️⃣ | 1F352,1F34B,keycap | simbol slot klasik/777 | 🍒🍒🍒 |
| 🐉🐯🐰🐭🀄🧨 | 1F409,1F42F,1F430,1F42D,1F004 | fortune/mahjong series | 🀄 mahjong |
| ✅✔️🔒🛡️📲👇👉🔗 | 2705,2714,1F512,1F6E1,1F4F2,1F447,1F449,1F517 | resmi/aman/CTA/link | 👇 link di bio 🔗 |
| ❤️💙💚 (apit brand) | 2764,1F499,1F49A | penanda brand | ❤️brand88❤️ (pola terindeks [S10]) |

Pola: (a) substitusi kata (🎰=slot), (b) substitusi huruf langka (🅰=a, Ⓜ=m — itu enclosed), (c) stuffing awal/akhir (🔥🔥🔥 gacor 🔥🔥🔥), (d) antar huruf, (e) urutan naratif (depo💸→spin🎰→maxwin🏆→wd💰), (f) emoji saja + brand. ID: emoji dihitung sebagai fitur anomali [S2], apit hati terindeks [S10]; pemetaan spesifik di atas sebagian inferensi. Normalisasi: emoji→token makna (🎰→SLOT) lebih baik daripada hapus untuk TF-IDF; hapus untuk collapse antar-huruf. K=T (keyword tak ada), T=S (emoji sebagai fitur), B=S–T ([UNK]/token langka), C=S (byte sequence khas).

#### 2.12 Phonetic/slang respelling
Indonesia: onlen (online), juday/judol, gacorr/gacoor, maxwinn/mekswin, jepe/jekpot, depo/depos, wd/wede, rungkad/rungkat, boncos, petir, kakek (zeus), pola, bocoran, scatter→scater/sketer, situs→saitus, link→ling, daftar→daptar, menang→menank, cair→caer, hoki→hoky, cuan→tjuan (ejaan lama), slot→selot, togel→togel/togell, bandar→bandarr, admin→mimin (slang admin), cs→sies. Ejaan alay lama: 4ku, b4nget-style angka vokal (tumpang leet), huruf besar-kecil acak, akhiran -z/-s (gacorz), -uh/-eh. English/Hinglish/global: bettin, winnin, jackpott, cas1no, freebet→free bet, depo→dep0, withdraw→withdrw, gambling→gembling (ID juga), judi→jud1. ID: jargon ya [S7]; bentuk respelling spesifik sebagian inferensi — label sebagai slang, jangan klaim frekuensi. Normalisasi: kamus slang + repeat-collapse + leet-fold; stemming Indonesia membantu sebagian (menang→menang, kemenangan→menang) tapi merusak brand. K=T, T=S, B=R–S (konteks semantik IndoBERT kuat di sini), C=S.

#### 2.13 Misspelling, case mixing, reversed
Deliberate misspelling: slot→slott/selot/slotz, gacor→gacorr/gacorrr, casino→kasino/casinoo, jackpot→jekpot/jackpott. Case: SLOT, Slot, sLoT, gAcOr, aLtErNaTiNg, MAXWIN, MaxWin (CamelCase sah). Case folding menyelesaikan semua case mixing — paper RF memakai case folding [S2]; fitur persentase kapital tetap sinyal. Reversed: slot→tols, gacor→rocag, maxwin→niwxam, judi→iduj; reversed+turned §2.3. ID: kapital ya sebagai fitur [S2]; reversed TIDAK DITEMUKAN. K: case=R bila case-insensitive, misspell/reverse=T. T: case R, misspell S, reverse T. B: case R (uncased), misspell S, reverse T. C: case S (byte beda, perlu augmentasi), reverse S–T.

#### 2.14 Encoding — bukti publik vs literatur guard
| Encoding | Contoh "slot gacor" sintetis | Bukti judol publik ID | Bukti global |
|---|---|---|---|
| Base64 | c2xvdCBnYWNvcg== | **TIDAK DITEMUKAN** | LLM guard bypass ya [S29] |
| Hex | 736c6f74206761636f72 | TIDAK DITEMUKAN | Guard ya [S29] |
| ROT13 | fybg tnppbe | TIDAK DITEMUKAN | Guard ya [S29] |
| Caesar lain | tmun hbdps (+1) | TIDAK DITEMUKAN | Cipher literature |
| URL encoding | %73%6C%6F%74 | TIDAK DITEMUKAN di komentar; masuk akal di URL | Web umum |
| HTML entity | &#115;&#108;&#111;&#116; | TIDAK DITEMUKAN (platform merender/menolak) | Web umum |
| Morse | ... .-.. --- - | TIDAK DITEMUKAN | Cipher/LLM ya |
| Binary | 01110011... | TIDAK DITEMUKAN | LLM ya |
| Punycode (domain) | xn--... | Inferensi domain, bukan komentar | Homograph domain |
| Unicode escape | \u0073\u006c... | TIDAK DITEMUKAN | LLM/code |

Alasan inferensi: encoding menghancurkan keterbacaan manusia awam — tujuan spam promosi adalah dibaca calon pemain, bukan hanya lolos filter; encoding cocok untuk payload ke LLM, bukan iklan ke manusia. **Jangan masukkan encoding ke augmentasi utama**; jadikan slice adversarial terpisah berlabel jelas, atau model belajar jalan pintas yang tak ada di distribusi nyata. Normalisasi: decode-then-check. K=T, T=T, B=T, C=T (kecuali dilatih khusus).

#### 2.15 Semantic / template
| Template | Struktur sintetis (slot isian) | ID? | Kesulitan |
|---|---|---|---|
| Fake testimonial | [sapaan/waktu] + [depo kecil] + [main di brand88] + [menang/wd besar] + [terima kasih admin] | Inferensi kuat; testimoni di materi promosi terindeks | K=S (tanpa keyword judi), T=S, B=R–S (semantik), C=S |
| Salam brand | "salam dari brand88", "sehat selalu, salam brand88" + komentar normal | **Ya** (sampel paper RF pola ini [S2]) | K=T, T=S, B=S, C=S |
| Timestamp bait | [0:02] + [pujian video] + [brand88 terbaik menang mudah] | **Ya** fitur timestamp [S2] | S semua |
| Reaksi palsu/keluhan | "muncul lagi promosi brand88" (mengulang brand seolah kesal) | **Ya** terindeks [S10] | S; label policy menentukan |
| Contact lure | [pola/bocoran] + [wa/dm/link bio] | Inferensi | S |
| Brand+number only | hanya "brand88" / emoji+brand88 | Ya sebagai pola [S2] | K=T, T=S, B=T, C=S |
| Bait question | "ada yang pernah wd di brand88?", "ini situs apa sih?" | Inferensi | S–T |
| Code-switching | ID+EN: "best slot gacor today, depo now"; ID+daerah | Inferensi | S |
| Hashtag/mention stuffing | #slotgacor #maxwin #judionline @akun | Global; ID inferensi | R–S (hashtag = keyword) |
| Authority impersonation | mengaku admin/cs/orang dalam, "bocoran admin" | Ya jargonnya [S7] | S |
| Urgency/scarcity | "hari ini saja", "jam gacor sekarang", "slot terbatas" | Inferensi | S |
| Social proof angka | "sudah 10rb member wd" | Inferensi | S |
| Cover text panjang | cerita/komentar video asli + brand disisipkan di tengah/akhir | **Ya** kriteria brand insertion [S6] | T untuk K/T, S B/C |

---

### 3. Combination patterns & intensity levels

Stacking realistis (inferensi dari pola terindeks [S2][S3][S10] + mekanisme): spammer mengobfuskasi **brand dan keyword terkuat**, membiarkan kata pendukung terbaca, karena keterbacaan = konversi.

| Level | Komposisi | Contoh sintetis |
|---|---|---|
| L0 polos | keyword ASCII | slot gacor depo wd |
| L1 ringan | 1 keluarga, 1 token: case/leet/repeat/slang | SLOT gacorr, sl0t gacor |
| L2 sedang | math/fullwidth brand + promo polos + emoji/angka | 𝗕𝗥𝗔𝗡𝗗𝟴𝟴 slot gacor 🔥, ｂｒａｎｄ８８ maxwin |
| L3 berat | brand math campur style + spaced/dotted promo + emoji + testimoni/timestamp | 0:02 keren 𝕭𝖗𝖆𝖓𝖉88 s.l.o.t g a c o r ⚡ wd cair 💰 |
| L4 sangat berat | homoglyph+invisible+combining+leet sekaligus | hampir tak terbaca; **tidak realistis untuk promosi**, hanya slice adversarial |

Kombinasi yang terdokumentasi/terindeks: math Unicode brand + angka (sampel RF [S2]), fullwidth brand (fitur RF), timestamp+brand+menang mudah (sampel RF), salam+brand sans-bold+angka math, 0-mengganti-O + apit emoji hati + bold-italic Unicode [S10], decorative+dotted+leet+homoglyph sebagai daftar kemampuan detektor [S3]. Kombinasi lain (zero-width+circled+Zalgo dll.) = **inferensi/augmentasi**, bukan dokumentasi. ATN global: insertion (punct/whitespace/zero-width/emoji) dan replacement (fun fonts/similar chars/unicode) adalah dua kategori besar [S20]; taxonomy special-character: Unicode manipulation, homoglyph, structural perturbation, encoding [S13].

Prinsip evaluasi: laporkan performa per level L0–L3 dan per keluarga tunggal sebelum kombinasi; kombinasi L4 jangan dicampur ke test utama.

### 4. Prevalence kuantitatif

**Per keluarga obfuskasi di dataset/paper Indonesia: TIDAK DITEMUKAN.** Pencarian menemukan:
- XGBoost TF-IDF: 10.220 komentar, akurasi 91%, homoglyph disebut kualitatif [S1].
- IndoBERT JIPI: 8.793 komentar bersih dari 9.056, akurasi 99,54% [S30] — preprocessing cleaning/normalisasi/stopword/stemming, tanpa rincian keluarga.
- RF hybrid: 2.708 komentar (671 judol 24,8%), akurasi 94,65%, F1 judol 0,89, brand+angka fitur terkuat [S2] — feature importance bukan prevalensi.
- Komdigi/AITF: 16.650 komentar seimbang [S6] — tanpa rincian obfuskasi publik.
- Twitter RF: 10.607 komentar, "salam gacor"/maxwin disebut [S31].
- Widiyanto dkk.: 11.673 komentar, 10% gambling [S32].
- Defacement: frekuensi keyword di 453 webpage [S8] — bukan komentar, jangan ekstrapolasi.

Yang harus diukur labelling sendiri untuk prevalensi: untuk tiap komentar judol, multi-label keluarga (§5), denominator = semua judol (dan semua komentar), laporkan % + CI Wilson, co-occurrence matrix antar keluarga, distribusi intensitas L0–L3, per platform/video genre, dan inter-annotator agreement (Cohen/Fleiss kappa per keluarga langka). Pisahkan "ada di komentar" vs "mengobfuskasi keyword/brand" — emoji di komentar normal bukan obfuskasi. Tanpa itu, klaim "homoglyph paling umum" tidak berdasar.

### 5. Practical output

#### 5.1 Labelling schema
Label utama: `JUDOL_PROMO` / `BUKAN` / `MENTION_KRITIK_BERITA` (kelas ketiga atau sublabel; putuskan sebelum labelling, cf. perbedaan [S6] vs [S10]). Multi-label keluarga (boleh banyak): `MATH_BOLD, MATH_ITALIC, MATH_BOLDITALIC, MATH_SCRIPT, MATH_BOLDSCRIPT, MATH_FRAKTUR, MATH_BOLDFRAKTUR, MATH_DOUBLESTRUCK, MATH_SANS, MATH_SANSBOLD, MATH_SANSITALIC, MATH_SANSBOLDITALIC, MATH_MONO, MATH_MIXED, FULLWIDTH, CIRCLED, NEG_CIRCLED, SQUARED, NEG_SQUARED, PARENTHESIZED, REGIONAL_IND, SMALLCAPS, SUPERSCRIPT, SUBSCRIPT, TURNED_IPA, HOMO_CYRILLIC, HOMO_GREEK, HOMO_ARMENIAN, HOMO_CHEROKEE, HOMO_COPTIC, HOMO_OTHER_SCRIPT, LETTERLIKE, INVISIBLE_ZW, INVISIBLE_TAG_VS, BIDI, COMBINING_STRIKE, COMBINING_DIACRITIC, COMBINING_ENCLOSING, ZALGO, SPACED, UNICODE_WS, SEPARATOR_DOT, SEPARATOR_OTHER, TRANSPOSE, REPEAT, VOWEL_DROP, ABBREV_SLANG, CONCAT, CAMELCASE, LINEBREAK_FRAG, EMOJI_BETWEEN, LEET_LIGHT, LEET_MED, LEET_HEAVY, SYMBOL_SUB, CENSORED_STAR, EMOJI_SUB, EMOJI_STUFF, MISSPELL, CASE_MIX, REVERSED, ENCODING, SEM_TESTIMONIAL, SEM_SALAM_BRAND, SEM_TIMESTAMP, SEM_REAKSI_PALSU, SEM_CONTACT_LURE, SEM_BRAND_ONLY, SEM_BAIT_Q, SEM_CODESWITCH, SEM_HASHTAG, SEM_IMPERSONATION`. Keyword labels: `KW_CORE, KW_PROMO, KW_GAME_PROVIDER, KW_NUMBER, KW_BRANDNUM, KW_CONTACT` + span keyword yang diobfuskasi (start,end,normalized_form) bila memungkinkan. Metadata: intensitas L0–L3, target obfuskasi (brand/keyword/keduanya), keterbacaan manusia 1–3.

#### 5.2 Synthetic augmentation recipe per keluarga
Basis: template komentar sintetis + keyword §1 + brand fiktif pola name+angka (jangan brand nyata). Parameter: `p_token` = peluang token target diobfuskasi, `p_char` = peluang per huruf, intensitas.

| Keluarga | Recipe | Parameter realistis |
|---|---|---|
| Math style | petakan keyword/brand ke 1 style; 20% campur 2 style | p_token 0.5–1.0 brand, 0.2–0.6 keyword |
| Fullwidth/enclosed | petakan penuh token | p_token 0.3–0.8 |
| Smallcaps/super/sub | petakan; huruf tak ada tetap ASCII | p_token 0.2–0.5, bobot rendah |
| Homoglyph Cyrillic/Greek | ganti hanya huruf berlookalike | p_char 0.3–1.0; 1 huruf saja = kasus tersulit |
| Invisible | sisip 1 ZWSP di tengah keyword; varian antar huruf | 1 sisipan (utama), antar-huruf (slice) |
| Combining | 1 mark/huruf (strike/underline/diacritic) | p_char 0.5–1.0; Zalgo terpisah |
| Spaced/separator | gabung separator . / spasi / _ / * antar huruf | token keyword saja |
| Structural | swap 1 pasang, repeat 2–3x, vowel-drop, concat | 1 operasi/token |
| Leet | light 1 huruf, medium vokal, heavy +simbol | jangan leet angka brand |
| Symbol/censored | $/@/! atau * ganti vokal | 1–2 huruf |
| Emoji | stuffing 1–5, apit brand, antar huruf (slice) | posisi awal/akhir utama |
| Slang/misspell/case | kamus §2.12, repeat, alternating case | p_token 0.3–0.7 |
| Semantic | template §2.15 dengan isian acak | tanpa keyword judi di sebagian |
| Encoding | hanya slice adversarial terpisah | 0% training utama |
| Kombinasi | L1: 1 keluarga; L2: brand-unicode+emoji/angka; L3: +spaced/testimoni | proporsi usulan 40/35/20/5 (L0/L1/L2/L3) — **usulan, bukan prevalensi** |

Anti-leakage: brand fiktif train/test harus disjoint; template testimoni disjoint; style Unicode yang sama boleh, tapi laporkan slice style-unseen (mis. latih tanpa fraktur, uji fraktur) untuk menguji generalisasi CharCNN vs normalizer. Normalizer baseline urutan: strip invisible/tag/bidi → NFKC → skeleton/confusables → strip combining (NFD) → whitespace/separator collapse → spaced-collapse → leet/symbol-fold kontekstual → repeat-collapse → kamus slang → casefold. Simpan fitur anomali dari teks asli (brand+angka, %kapital, jumlah emoji/angka/karakter aneh, timestamp) seperti [S2] — normalisasi menghapus sinyal itu bila dibuang.

#### 5.3 Hard-negative list (ringkas untuk test)
slot waktu, slot parkir, bonus pelajaran, hero/buff/skin, gacor burung, pola baju, petir hujan, scatter plot, admin grup, daftar kuliah, login email, link bio jualan, menang lomba, dana cair, username gaming name88, timestamp asli, kritik judol, berita judol, edukasi anti-judol, mahjong tradisional, zeus mitologi, prediksi bola, depo kereta, jp Jepang. Target: minimal 15–25% test BUKAN adalah hard negative semacam ini, dilaporkan sebagai slice FP tersendiri.

#### 5.4 Matriks kesulitan ringkas (inferensi)
| Keluarga | Keyword | TF-IDF char+norm | IndoBERT raw | Byte CharCNN |
|---|---|---|---|---|
| Math/fullwidth/enclosed | T | R | T | S |
| Cyrillic/Greek homoglyph | T | S (R dgn skeleton) | T | S |
| Smallcaps/turned/IPA | T | S | T | S–T |
| Invisible | T | R dgn strip | T | S |
| Combining/Zalgo | T | R dgn strip | T | S |
| Spaced/separator | T | R–S | T | S |
| Leet/symbol/censored | T | R–S | S–T | R–S |
| Slang/abbrev/semantic | S–T | S | R–S | S |
| Brand+angka saja | T | S | T | S |
| Encoding | T | T | T | T |

Alasan: WordPiece IndoBERT memecah kata langka jadi subword dan karakter tak dikenal jadi [UNK] [S33]; CharCNN raw character robust ke misspelling/slang tetapi data-hungry [S34]; byte-level menghilangkan [UNK] namun memperpanjang sekuens (math/enclosed/emoji 3–4 byte per karakter).

## Could not verify
- Prevalensi per keluarga/subtipe di judol Indonesia: **TIDAK DITEMUKAN** (lihat §4).
- Pemakaian spesifik circled/squared/smallcaps/zero-width/tag/bidi/Zalgo/reversed/encoding/censored-star di komentar judol Indonesia: TIDAK DITEMUKAN dalam sumber yang terindeks; katalog memuatnya sebagai keluarga global + slice augmentasi berbobot rendah, bukan klaim pemakaian.
- Tabel homoglyph Armenian/Cherokee/Coptic/Deseret/Lisu/Vai bersifat kandidat font-dependent; verifikasi produksi wajib dari confusables.txt UTS #39 versi terpin [S4].
- Apakah NFKC implementasi tertentu melipat negative-circled/squared/letterlike: bervariasi; uji di pipeline sendiri dan laporkan versi Unicode/Python.
- Angka akurasi paper dikutip apa adanya dari abstrak/teks terindeks (index, bukan replikasi); dataset mereka tidak publik dalam pencarian ini sehingga tidak bisa diaudit ulang.
- Tidak ada live browsing komentar nyata dilakukan; contoh semua sintetis sesuai misi.

## Sources
Semua dibaca via web index 2026-12-24 WIB (index, kecuali S2 dibuka penuh). URL verbatim:
- [S1] https://jurnal.itg.ac.id/index.php/algoritma/article/download/3012/1812/21474
- [S2] https://jurnal.ubl.ac.id/index.php/expert/article/download/4536/3086
- [S3] https://extensiondownloader.com/extension/djggdnmjmnngdgpbngnpokkdfdigkilo
- [S4] https://dawid.dev/sec/unicode/unicode-confusables-skeleton
- [S5] https://textscrubr.com/blog/homoglyphs-explained/
- [S6] https://huggingface.co/MuhammadLuthfi14/KomdigiPNP-Judol-Classifier
- [S7] https://beautygraceessence.com/pahami/glosarium-istilah-judol/
- [S8] https://arxiv.org/pdf/2508.19368v1.pdf
- [S9] https://www.klikfengshui.com/blog/feng-shui/angka-angka-feng-shui-yang-membawa-hokky-benarkah-begitu
- [S10] https://kiatkoding.com/learn/decision-model-dengan-jev-memilah-komentar-dari-screenshot/1960
- [S11] https://en.wikipedia.org/wiki/Mathematical_Alphanumeric_Symbols
- [S12] https://freefontsgenerator.com/docs/mathematical-alphanumeric-symbols
- [S13] https://ar5iv.labs.arxiv.org/html/2508.14070
- [S14] https://freefontsgenerator.com/docs/fullwidth-text
- [S15] https://freefontsgenerator.com/docs/circled-letters-unicode
- [S16] https://fontfancy.com/small-caps-generator
- [S17] https://fancytextstyles.com/upside-down-text-generator
- [S18] https://thisdevtool.com/tools/homoglyph-detector
- [S19] https://freefontsgenerator.com/docs/zero-width-space
- [S20] https://ar5iv.labs.arxiv.org/html/2206.04137
- [S21] https://dawid.dev/sec/unicode/invisible-prompt-injection
- [S22] https://freefontsgenerator.com/docs/combining-diacritical-marks
- [S23] https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-6/
- [S24] https://www.penguinrandomhouseretail.com/book/?isbn=9780593804070
- [S25] https://xscript.net/leet-text
- [S26] https://ctffactory.com/learn/card-by-spec/240
- [S27] https://raw.githubusercontent.com/presidio-oss/hai-guardrails/HEAD/docs/guards/profanity.md
- [S28] https://emojisprout.com/gambling-emojis-usage-copy-paste/
- [S29] https://promptfoo.dev/lm-security-db/vuln/llm-guardrail-bypass-589f76c8
- [S30] https://jurnal.stkippgritulungagung.ac.id/index.php/jipi/article/download/8122/3732
- [S31] https://icobits.ubhinus.ac.id/index.php/ICoBITS/article/download/50/169/511
- [S32] https://archive.org/stream/23225-widiyanto/23225-Widiyanto_djvu.txt
- [S33] https://mbrenndoerfer.com/writing/wordpiece-tokenization-bert-subword-algorithm/handling-unknown-characters
- [S34] https://agihunt.info/en/papers/1509.01626
