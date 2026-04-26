"""
Mini-LLM v3 — Interaktiv AI model

Buyruqlar:
  /learn  — fakt o'rgat  (savol → javob)
  /read   — katta matn bilan LLM o'qit
  /ask    — javob ol (avval bilim bazasi, keyin LLM)
  /kb     — bilim bazasini ko'r
  /forget — faktni o'chir
  /info   — model holati
  /reset  — hamma narsani o'chir
  /quit   — chiqish

Qanday ishlaydi:
  Kichik faktlar  (/learn) → Bilim bazasida, 100% aniq javob
  Katta matnlar   (/read)  → LLM o'qitiladi
  /ask → avval bilim bazasi tekshiriladi, topilmasa LLM ishlatiladi
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os, json

# ─────────────────────────────────────────
#  SOZLAMALAR
# ─────────────────────────────────────────
MODEL_FILE  = "model.pt"
VOCAB_FILE  = "vocab.json"
CORPUS_FILE = "corpus.txt"
KB_FILE     = "knowledge.json"

BLOCK_SIZE    = 128
EMBED_DIM     = 192
NUM_HEADS     = 6
NUM_LAYERS    = 6
DROPOUT       = 0.1
LEARNING_RATE = 3e-4
DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'

# ─────────────────────────────────────────
#  BILIM BAZASI
# ─────────────────────────────────────────
class KnowledgeBase:
    def __init__(self):
        self.facts = {}

    def add(self, key, value):
        self.facts[key.lower().strip()] = value.strip()
        self.save()

    def query(self, text, threshold=0.4):
        text_lower = text.lower().strip()
        if text_lower in self.facts:
            return self.facts[text_lower]
        best_key, best_score = None, 0.0
        for key, val in self.facts.items():
            if key in text_lower:
                score = len(key) / max(len(text_lower), 1)
            elif text_lower in key:
                score = len(text_lower) / max(len(key), 1)
            else:
                wq = set(text_lower.split())
                wk = set(key.split())
                common = wq & wk
                score  = len(common) / max(len(wq | wk), 1) if common else 0
            if score > best_score:
                best_score, best_key = score, key
        if best_score >= threshold and best_key:
            return self.facts[best_key]
        return None

    def list_all(self):
        return self.facts

    def remove(self, key):
        removed = self.facts.pop(key.lower().strip(), None)
        if removed:
            self.save()
        return removed is not None

    def save(self):
        with open(KB_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.facts, f, ensure_ascii=False, indent=2)

    def load(self):
        if os.path.exists(KB_FILE):
            with open(KB_FILE, 'r', encoding='utf-8') as f:
                self.facts = json.load(f)

    def __len__(self):
        return len(self.facts)


# ─────────────────────────────────────────
#  TOKENIZER
# ─────────────────────────────────────────
class Vocab:
    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}

    def update(self, text):
        changed = False
        for c in text:
            if c not in self.char2idx:
                i = len(self.char2idx)
                self.char2idx[c] = i
                self.idx2char[i] = c
                changed = True
        return changed

    def encode(self, text):
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def decode(self, indices):
        return ''.join([self.idx2char.get(i, '?') for i in indices])

    def size(self):
        return len(self.char2idx)

    def save(self):
        with open(VOCAB_FILE, 'w', encoding='utf-8') as f:
            json.dump({
                'char2idx': self.char2idx,
                'idx2char': {str(k): v for k, v in self.idx2char.items()}
            }, f, ensure_ascii=False)

    def load(self):
        with open(VOCAB_FILE, 'r', encoding='utf-8') as f:
            d = json.load(f)
            self.char2idx = d['char2idx']
            self.idx2char = {int(k): v for k, v in d['idx2char'].items()}


# ─────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.k    = nn.Linear(EMBED_DIM, head_size, bias=False)
        self.q    = nn.Linear(EMBED_DIM, head_size, bias=False)
        self.v    = nn.Linear(EMBED_DIM, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, _ = x.shape
        k, q    = self.k(x), self.q(x)
        w = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        w = w.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        w = self.drop(F.softmax(w, dim=-1))
        return w @ self.v(x)

class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        hs         = EMBED_DIM // NUM_HEADS
        self.heads = nn.ModuleList([Head(hs) for _ in range(NUM_HEADS)])
        self.proj  = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.drop  = nn.Dropout(DROPOUT)

    def forward(self, x):
        return self.drop(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(EMBED_DIM, 4 * EMBED_DIM), nn.GELU(),
            nn.Linear(4 * EMBED_DIM, EMBED_DIM), nn.Dropout(DROPOUT),
        )
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHead()
        self.ffn  = FFN()
        self.ln1  = nn.LayerNorm(EMBED_DIM)
        self.ln2  = nn.LayerNorm(EMBED_DIM)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class MiniLLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb    = nn.Embedding(vocab_size, EMBED_DIM)
        self.pos_emb    = nn.Embedding(BLOCK_SIZE, EMBED_DIM)
        self.blocks     = nn.Sequential(*[Block() for _ in range(NUM_LAYERS)])
        self.ln         = nn.LayerNorm(EMBED_DIM)
        self.lm_head    = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x    = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=DEVICE))
        x    = self.ln(self.blocks(x))
        logits = self.lm_head(x)
        loss   = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_tokens, temperature=0.8, top_k=40):
        for _ in range(max_tokens):
            idx_c  = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_c)
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            idx   = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx


# ─────────────────────────────────────────
#  MODEL MENEJERI
# ─────────────────────────────────────────
class ModelManager:
    def __init__(self):
        self.vocab         = Vocab()
        self.model         = None
        self.trained_chars = 0
        self.train_count   = 0

    def _build_model(self):
        return MiniLLM(self.vocab.size()).to(DEVICE)

    def _default_vocab(self):
        base = (" \n\tabcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-_'\"():;/"
                "oʻgʻOʻGʻ"
                "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
                "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
        self.vocab.update(base)

    def load_or_create(self):
        if os.path.exists(MODEL_FILE) and os.path.exists(VOCAB_FILE):
            try:
                self.vocab.load()
                ckpt = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=False)
                self.model         = self._build_model()
                self.model.load_state_dict(ckpt['state_dict'])
                self.trained_chars = ckpt.get('trained_chars', 0)
                self.train_count   = ckpt.get('train_count', 0)
                print(f"✅ Model yuklandi  |  Vocab: {self.vocab.size()}  "
                      f"|  O'qitish: {self.train_count}x  "
                      f"|  Ko'rilgan: {self.trained_chars:,} belgi")
            except Exception as e:
                # Eski versiya bilan mos kelmaydigan checkpoint — tozalab yangi yaratamiz
                print(f"⚠️  Eski model fayli yangi versiya bilan mos emas.")
                print(f"   Sabab: {e}")
                print(f"   🗑️  Eski fayllar o'chirilmoqda va yangi model yaratilmoqda...")
                for f in [MODEL_FILE, VOCAB_FILE]:
                    if os.path.exists(f):
                        os.remove(f)
                # corpus.txt saqlanib qoladi — matnlar yo'qolmaydi
                self.vocab = Vocab()
                self.trained_chars = 0
                self.train_count   = 0
                self._default_vocab()
                self.model = self._build_model()
                print(f"✅ Yangi model yaratildi.")
                # Agar corpus mavjud bo'lsa, qayta o'qit
                if os.path.exists(CORPUS_FILE):
                    print(f"📚 Corpus topildi — qayta o'qitilmoqda...")
                    with open(CORPUS_FILE, 'r', encoding='utf-8') as cf:
                        corpus = cf.read().strip()
                    if len(corpus) > BLOCK_SIZE + 1:
                        # corpus.txt ni tozalab, train_on_text qayta yig'sin
                        os.remove(CORPUS_FILE)
                        self.train_on_text(corpus)
        else:
            print("🆕 Yangi model yaratildi.")
            self._default_vocab()
            self.model = self._build_model()

    def _expand_vocab(self, text):
        old_size = self.vocab.size()
        changed  = self.vocab.update(text)
        if not changed or self.model is None:
            return

        new_size  = self.vocab.size()
        old_sd    = self.model.state_dict()
        new_model = MiniLLM(new_size).to(DEVICE)
        new_sd    = new_model.state_dict()

        with torch.no_grad():
            for key in new_sd:
                if key not in old_sd:
                    continue
                ow, nw = old_sd[key], new_sd[key]
                if ow.shape == nw.shape:
                    new_sd[key] = ow.clone()
                elif key == 'tok_emb.weight':
                    new_sd[key][:old_size] = ow
                elif key == 'lm_head.weight':
                    new_sd[key][:old_size] = ow
                elif key == 'lm_head.bias':
                    new_sd[key][:old_size] = ow

        new_model.load_state_dict(new_sd)
        self.model = new_model
        print(f"   📖 Vocab kengaydi: {old_size} → {new_size} belgi")

    def train_on_text(self, text, iterations=None, batch_size=32):
        # Corpusga qo'shib saqla
        with open(CORPUS_FILE, 'a', encoding='utf-8') as f:
            f.write("\n" + text)

        # To'liq corpusni o'qi
        with open(CORPUS_FILE, 'r', encoding='utf-8') as f:
            corpus = f.read()

        print(f"   📚 Jami corpus: {len(corpus):,} belgi")

        if len(corpus) < BLOCK_SIZE + 1:
            print(f"   ⚠️  Corpus hali juda kichik ({len(corpus)} belgi).")
            print(f"       Kamida {BLOCK_SIZE * 10} belgi bo'lsa yaxshi natija beradi.")
            print(f"       /read bilan ko'proq matn yuboring va qayta urinib ko'ring!")
            # Shunga qaramay saqlab qo'yaq
            self._expand_vocab(corpus)
            self.save()
            return None

        self._expand_vocab(corpus)

        data    = torch.tensor(self.vocab.encode(corpus), dtype=torch.long)
        n       = int(0.9 * len(data))
        train_d = data[:n]

        iters = iterations or min(3000, max(500, len(corpus) // 4))
        print(f"   🔧 Iteratsiya: {iters}")

        def get_batch():
            ms = len(train_d) - BLOCK_SIZE
            bs = min(batch_size, max(1, ms))
            ix = torch.randint(max(1, ms), (bs,))
            x  = torch.stack([train_d[i:i+BLOCK_SIZE]     for i in ix])
            y  = torch.stack([train_d[i+1:i+BLOCK_SIZE+1] for i in ix])
            return x.to(DEVICE), y.to(DEVICE)

        opt    = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE)
        sch    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        self.model.train()
        losses = []
        step   = max(1, iters // 5)

        print("   ⏳ O'qitilmoqda...")
        for i in range(iters):
            xb, yb = get_batch()
            _, loss = self.model(xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step(); sch.step()
            losses.append(loss.item())
            if (i + 1) % step == 0:
                avg = sum(losses[-step:]) / step
                bar = "█" * int((1 - min(avg / 4, 1)) * 20)
                print(f"   [{i+1:>{len(str(iters))}}/{iters}] loss: {avg:.4f}  {bar}")

        self.trained_chars += len(corpus)
        self.train_count   += 1
        self.save()
        return sum(losses[-50:]) / max(50, 1)

    def generate(self, prompt="", max_tokens=200, temperature=0.8):
        self.model.eval()
        enc = self.vocab.encode(prompt) if prompt else [0]
        if not enc:
            enc = [0]
        ctx = torch.tensor([enc], dtype=torch.long, device=DEVICE)
        out = self.model.generate(ctx, max_tokens, temperature=temperature)
        return self.vocab.decode(out[0].tolist())

    def save(self):
        self.vocab.save()
        torch.save({
            'state_dict':    self.model.state_dict(),
            'vocab_size':    self.vocab.size(),
            'trained_chars': self.trained_chars,
            'train_count':   self.train_count,
        }, MODEL_FILE)

    def info(self):
        params      = sum(p.numel() for p in self.model.parameters())
        corpus_size = os.path.getsize(CORPUS_FILE) if os.path.exists(CORPUS_FILE) else 0
        print(f"""
📊 Model holati:
   Parametrlar   : {params/1e6:.2f}M
   Vocab         : {self.vocab.size()} belgi
   O'qitish      : {self.train_count}x
   Corpus        : {corpus_size:,} bayt
   Qurilma       : {DEVICE}
""")


# ─────────────────────────────────────────
#  YORDAMCHI
# ─────────────────────────────────────────
def get_multiline(prompt=""):
    print(prompt)
    lines = []
    while True:
        try:
            line = input()
            if line.strip().upper() == "END":
                break
            lines.append(line)
        except EOFError:
            break
    return "\n".join(lines).strip()


# ─────────────────────────────────────────
#  ASOSIY TSIKL
# ─────────────────────────────────────────
def main():
    print("""
╔════════════════════════════════════════════╗
║           Mini-LLM  v3                     ║
╠════════════════════════════════════════════╣
║  /learn  — fakt o'rgat (savol → javob)     ║
║  /read   — katta matn bilan LLM o'qit      ║
║  /ask    — javob ol                        ║
║  /kb     — bilim bazasini ko'r             ║
║  /forget — faktni o'chir                   ║
║  /info   — model holati                    ║
║  /reset  — hamma narsani o'chir            ║
║  /quit   — chiqish                         ║
╚════════════════════════════════════════════╝
""")

    mgr = ModelManager()
    mgr.load_or_create()

    kb = KnowledgeBase()
    kb.load()
    print(f"📖 Bilim bazasi: {len(kb)} ta fakt\n")

    while True:
        try:
            cmd = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Xayr!")
            break

        if not cmd:
            continue

        # ── /learn ────────────────────────────
        elif cmd.startswith("/learn"):
            print("\n❓ Savol (kalit so'z):")
            key = input("   > ").strip()
            if not key:
                print("   ⚠️  Bo'sh bo'lmasin.")
                continue
            print("💬 Javob:")
            val = input("   > ").strip()
            if not val:
                print("   ⚠️  Bo'sh bo'lmasin.")
                continue
            kb.add(key, val)
            print(f"   ✅ Saqlandi: '{key}' → '{val}'")

        # ── /read ─────────────────────────────
        elif cmd.startswith("/read"):
            text = get_multiline("\n📥 Matn yuboring (oxiriga END yozing):")
            if not text:
                print("   ⚠️  Matn bo'sh.")
                continue
            print(f"\n   📄 {len(text):,} belgi qabul qilindi.")
            final_loss = mgr.train_on_text(text)
            if final_loss is not None:
                q = "🟢 Zo'r" if final_loss < 1.5 else "🟡 O'rta" if final_loss < 2.5 else "🔴 Zaif"
                print(f"\n   ✅ Tugadi! Loss: {final_loss:.4f}  {q}")
                print(f"   💾 Saqlandi → {MODEL_FILE}")

        # ── /ask ──────────────────────────────
        elif cmd.startswith("/ask"):
            parts  = cmd.split(maxsplit=1)
            prompt = parts[1].strip() if len(parts) > 1 else input("   Savol: ").strip()

            # Bilim bazasini tekshir
            kb_answer = kb.query(prompt)
            if kb_answer:
                print(f"\n{'─'*50}")
                print(f"📖 {kb_answer}")
                print(f"{'─'*50}")
                continue

            # LLM
            try:
                t = input("   Temperature (default 0.8): ").strip()
                temp = float(t) if t else 0.8
                temp = max(0.1, min(2.0, temp))
            except ValueError:
                temp = 0.8
            try:
                n = input("   Necha belgi (default 200): ").strip()
                toks = int(n) if n else 200
            except ValueError:
                toks = 200

            print(f"\n{'─'*50}")
            print(mgr.generate(prompt, max_tokens=toks, temperature=temp))
            print(f"{'─'*50}")

        # ── /kb ───────────────────────────────
        elif cmd == "/kb":
            facts = kb.list_all()
            if not facts:
                print("   📭 Bilim bazasi bo'sh. /learn bilan to'ldiring.")
            else:
                print(f"\n📖 Bilim bazasi ({len(facts)} ta fakt):")
                for i, (k, v) in enumerate(facts.items(), 1):
                    print(f"   {i:>3}. '{k}'  →  '{v}'")

        # ── /forget ───────────────────────────
        elif cmd.startswith("/forget"):
            parts = cmd.split(maxsplit=1)
            key   = parts[1].strip() if len(parts) > 1 else input("   O'chirish kaliti: ").strip()
            if kb.remove(key):
                print(f"   🗑️  '{key}' o'chirildi.")
            else:
                print(f"   ⚠️  '{key}' topilmadi. /kb bilan ro'yxatni ko'ring.")

        # ── /info ─────────────────────────────
        elif cmd == "/info":
            mgr.info()
            print(f"   Bilim bazasi: {len(kb)} ta fakt")

        # ── /reset ────────────────────────────
        elif cmd == "/reset":
            c = input("   ⚠️  Hamma narsa o'chadi! (ha/yo'q): ").strip().lower()
            if c in ("ha", "h", "yes", "y"):
                for f in [MODEL_FILE, VOCAB_FILE, CORPUS_FILE, KB_FILE]:
                    if os.path.exists(f): os.remove(f)
                mgr = ModelManager()
                mgr.load_or_create()
                kb  = KnowledgeBase()
                print("   🆕 Hammasini tozalandi.")
            else:
                print("   ↩️  Bekor.")

        # ── /quit ─────────────────────────────
        elif cmd in ("/quit", "/exit", "/q"):
            print("👋 Xayr!")
            break

        else:
            print("   ❓ Noma'lum buyruq.")


if __name__ == "__main__":
    main()