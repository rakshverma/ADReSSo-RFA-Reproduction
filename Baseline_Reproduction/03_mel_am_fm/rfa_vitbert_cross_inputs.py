# ==== Baseline reproduction 02-04: RFA ViT-BERT with cross-spectrogram ViT input channels ====
#      Instead of [X, dX, ddX] of ONE spectrogram, the three ViT channels hold the same order of all three spectrograms:
#        02 delta   : [dMel,  dAM,  dFM ]      03 raw : [Mel, AM, FM]      04 ddelta : [ddMel, ddAM, ddFM]
#      Reference rows in the same run: the paper's inputs mel / am / fm = [X, dX, ddX].
#      Each channel is computed and resized to 224 x 224 exactly as in the authors' notebook (no normalisation).
#      Original header (experiment 01) follows.
# ---- Baseline reproduction 01: RFA ViT-BERT with the classifier head AS DESCRIBED IN THE PAPER ----
#      Gogoi et al. 2025, "Leveraging AM and FM Rhythm Spectrograms for Dementia Classification and Assessment"
#      (arXiv 2506.00861), Table 2 (Mel / FM / AM ViT-BERT) on ADReSSo-2021, rebuilt from the raw audio.
#      Head: concat(ViT 768, BERT 768) = 1536 -> ONE Linear(1536, 2) -> softmax  (3,074 trainable params, paper Sec. 3.2).
#      Everything else follows the authors' notebook (End-to-end-ViTs-BERT.ipynb). Handcrafted / regression parts are
#      not run here (RUN_HANDCRAFTED = False).
# Follows the authors' code (github.com/seemark11/DhiNirnayaAMFM): features/*.py + models/*/ml_models/*.py
# for the handcrafted system (Tables 1, 4) and models/classification/dl_models/End-to-end-ViTs-BERT.ipynb
# for ViT-BERT (Tables 2, 4). Kaggle: GPU T4 x2, Internet ON, the raw ADReSSo21 folder as a private dataset.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pysptk", "optuna", "pydub"], check=False)

import os, re, json, copy, time, random, threading, warnings, wave as _wave
from pathlib import Path
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore"); os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, pandas as pd, librosa, soundfile as sf, scipy.io.wavfile as wavio, torch, torch.nn as nn
import torch.nn.functional as Fnn, timm, optuna, pysptk
from pydub import AudioSegment
from scipy.signal import hilbert, find_peaks
from scipy.ndimage import median_filter
from scipy.fftpack import dct
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_squared_error
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, BertTokenizer, BertModel
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------- settings (paper / authors' code)
SEARCH_ROOT = os.environ.get("ADRESSO_SEARCH_ROOT", "/kaggle/input")
WORK = Path(os.environ.get("RFA_WORK", "/kaggle/working/rfa_exact"))
SMOKE = int(os.environ.get("RFA_SMOKE", "0"))      # >0: tiny local test on that many files per split
# Handcrafted (paper Sec. 3.1 / 4.2): 5 s windows, 100 segments, N = 6 rhythm formants, C = 2..4.
# (features/main.py defaults to 200 strides; the paper states 100 segments - set HC_STRIDES = 200 to follow the code.)
HC_WINDOW, HC_STRIDES, N_RFORM, DCT_NUMS = 5, 100, 6, (2, 3, 4)
OPTUNA_TRIALS = 150 if not SMOKE else 3
OPTUNA_SEED = None              # the authors' studies are unseeded (results vary run to run); set an int to fix
# ViT-BERT (notebook): 3 s windows, 224 strides, ViT input [X, dX, ddX] 224x224, seeds 1, 3, 4.
VIT_WINDOW, VIT_STRIDES, VIT_SEEDS = 3, 224, [1, 3, 4]
VIT_MODELS = {"vit_base_patch16_224.augreg_in21k": "paper footnote"}   # the ViT named in the paper (footnote 2)
AUGMENT = True                  # notebook applies augment_chunk() to every concatenated file (train AND test)
AUG_SEED = 0                    # the notebook's random module is unseeded; fixed here for repeatability
HEADS = ["paper_fc", "notebook_mlp"]   # paper text: Linear(1536, 2) = 3,074 params; notebook: 256-d MLP (~526k)
COMBOS = {"delta": 1, "raw": 0, "ddelta": 2}   # which channel of each [X, dX, ddX] image goes into [Mel, AM, FM]
INPUTS = [c for c in os.environ.get("RFA_INPUTS", "delta,raw,ddelta,mel,am,fm").split(",") if c]
RUN_HANDCRAFTED = False                # Table 1 / Table 4 handcrafted features are not part of this experiment
WORK.mkdir(parents=True, exist_ok=True)
N_GPU = torch.cuda.device_count()
DEV0 = "cuda:0" if N_GPU else ("mps" if torch.backends.mps.is_available() else "cpu")
DEV1 = "cuda:1" if N_GPU > 1 else DEV0

# ---------------------------------------------------------------- 1. find raw ADReSSo files (by file name)
allf = [Path(d) / f for d, _, fs in os.walk(SEARCH_ROOT, followlinks=True) for f in fs
        if "progression" not in d.lower() and "output_train" not in d.lower()]   # only raw challenge files
wav = {p.stem.lower(): p for p in allf if p.suffix.lower() == ".wav" and re.fullmatch(r"adrs(o\d+|dt\d+)", p.stem.lower())}
seg = {p.stem.lower(): p for p in allf if p.suffix.lower() == ".csv" and "segment" in str(p).lower()}
def find_csv(name, cols):
    for p in allf:
        if p.name.lower() == name:
            t = pd.read_csv(p)
            if cols <= set(t.columns): return t
    raise SystemExit(f"{name} with columns {cols} not found")
task1 = find_csv("task1.csv", {"ID", "Dx"}).assign(ID=lambda d: d.ID.str.lower()).set_index("ID")
task2 = find_csv("task2.csv", {"ID", "MMSE"}).assign(ID=lambda d: d.ID.str.lower()).set_index("ID")
mmse_tr = next(pd.read_csv(p) for p in allf if "mmse" in p.name.lower() and p.suffix == ".csv"
               and {"adressfname", "mmse"} <= set(pd.read_csv(p).columns))
mmse_tr = mmse_tr.assign(adressfname=mmse_tr.adressfname.str.lower()).set_index("adressfname")
meta = []
for sid, p in wav.items():
    parts = [x.lower() for x in p.parts]
    if sid.startswith("adrso"):
        cls = "ad" if "ad" in parts else "cn" if "cn" in parts else None
        if cls: meta.append({"id": sid, "split": "train", "dx": cls, "mmse": mmse_tr.loc[sid, "mmse"], "wav": str(p)})
    else:
        meta.append({"id": sid, "split": "test", "dx": "ad" if task1.loc[sid, "Dx"] == "ProbableAD" else "cn",
                     "mmse": task2.loc[sid, "MMSE"], "wav": str(p)})
meta = pd.DataFrame(meta)
meta["seg"] = [str(seg.get(i, "")) for i in meta.id]
# notebook order: training IDs listed cn first, then ad (create_csv_from_directories); test as in task1.csv
meta["o"] = [(0 if s == "train" else 1, 0 if (s == "train" and d == "cn") else 1, i) for s, d, i in zip(meta.split, meta.dx, meta.id)]
meta = meta.sort_values("o").drop(columns="o").reset_index(drop=True)
if SMOKE:
    meta = pd.concat([meta[meta.split == s].groupby("dx").head(SMOKE) for s in ("train", "test")]).reset_index(drop=True)
print(meta.groupby(["split", "dx"]).size().to_frame("raw recordings").T)

# ---------------------------------------------------------------- 2. participant-only audio, two ways (as the authors)
(WORK / "hc_audio").mkdir(exist_ok=True); (WORK / "dl_audio").mkdir(exist_ok=True)
def add_gaussian_noise(audio, std=0.005):                       # notebook cell 11
    return audio + np.random.normal(0, std, audio.shape)
def apply_speed_perturbation(chunk, speed_factor):
    # Called by the notebook but never defined in it; implemented as a plain resampling speed change
    # (tempo and pitch shift together), the usual meaning of "speed perturbation". Documented assumption.
    return librosa.resample(chunk, orig_sr=int(16000 * speed_factor), target_sr=16000)
def augment_chunk(chunk, sr):                                   # notebook cell 11
    t = random.choice(["none", "speed", "noise"])
    if t == "noise": chunk = add_gaussian_noise(chunk)
    elif t == "speed": chunk = apply_speed_perturbation(chunk, random.uniform(0.9, 1.1))
    return chunk
def write_wav16(path, y, sr):
    """sf.write(path, y, sr) as in the notebook = 16-bit PCM WAV. Written explicitly (float32, clipped to [-1, 1])
    because some Kaggle soundfile/libsndfile builds reject float64 input; scipy writer as a fallback."""
    y = np.clip(np.nan_to_num(np.asarray(y, dtype=np.float32)), -1.0, 1.0)
    path = str(path)
    try:
        sf.write(path, y, int(sr), subtype="PCM_16", format="WAV")
    except Exception:
        if os.path.exists(path): os.remove(path)
        wavio.write(path, int(sr), (y * 32767).astype(np.int16))
random.seed(AUG_SEED); np.random.seed(AUG_SEED)
keep_hc, keep_dl = [], []
for r in meta.itertuples():
    s = pd.read_csv(r.seg); par = s[s["speaker"] == "PAR"]
    if par.empty: continue                                      # both pipelines skip files without PAR speech
    # (a) handcrafted: features/pre_processing_audio_files_*.py - pydub ms slicing, native rate, PCM export
    out = WORK / "hc_audio" / f"{r.id}_combined.wav"
    if not out.exists():
        a = AudioSegment.from_wav(r.wav); comb = AudioSegment.empty()
        for b, e in zip(par["begin"], par["end"]): comb += a[b:e]
        comb.export(out, format="wav")
    keep_hc.append(r.id)
    # (b) ViT-BERT: notebook generate_paths_adresso(chunk=False) - librosa 16 kHz, concat, augment_chunk, sf.write
    out = WORK / "dl_audio" / f"{r.id}_adresso_concat.wav"
    if out.exists() and out.stat().st_size < 1000: out.unlink()   # broken file left by an interrupted run
    if not out.exists():
        y, sr = librosa.load(r.wav, sr=16000)
        cat = np.concatenate([y[int(int(b) / 1000 * sr):int(int(e) / 1000 * sr)] for b, e in zip(par["begin"], par["end"])])
        write_wav16(out, augment_chunk(cat, sr) if AUGMENT else cat, sr)
    keep_dl.append(r.id)
print(f"participant audio: handcrafted {len(keep_hc)} files, ViT-BERT {len(keep_dl)} files (paper: 161 train / 70 test)")

# ---------------------------------------------------------------- 3. RFA code, copied from the authors
amspecfreqmin, amspecfreqmax, fmspecfreqmin, fmspecfreqmax, spectrumpower = 0, 10, 0, 10, 1
def spectrogramarray(signal, fs, specfreqmin, specfreqmax, spectrumpower, specwindowsecs, specstrides):
    """features/module_spectrogram.py (returns magnitudes and frequencies)."""
    period = 1 / fs; signallen = len(signal)
    windowlen = int(round(specwindowsecs * fs)); signalleneffective = signallen - windowlen
    stride = int(round(signalleneffective / specstrides))
    counterstart = np.array(range(0, signalleneffective, stride)); counterend = counterstart + windowlen
    magarray, freqarray = [], []
    for cs, ce in zip(counterstart, counterend):
        segm = np.array(list(np.abs(signal[cs:ce])))
        magarray += [abs(np.fft.rfft(segm))]; freqarray += [np.abs(np.fft.rfftfreq(segm.size, period))]
    spectrummax = int(round(fs / 2)); rowlen = len(freqarray[0]); eph = int(round(rowlen / spectrummax))
    sfmin, sfmax = int(np.floor(specfreqmin * eph)), int(np.ceil(specfreqmax * eph))
    return np.array([x[sfmin:sfmax] for x in magarray]) ** spectrumpower, np.array([x[sfmin:sfmax] for x in freqarray])
spectrogramarray_v1 = spectrogramarray   # notebook cell 21: same computation (also returns max-trajectories, unused)

def f0estimate_rapt(path, fs):           # module_F0 (RAPT via pysptk, as in the paper and notebook cell 19)
    x, fs = librosa.load(path, sr=fs); x = x - np.mean(x); x = x / float(np.max(np.abs(x)))
    size_frameS, size_stepS = 0.03 * fs, 0.01 * fs; overlap = size_stepS / size_frameS
    F0 = pysptk.sptk.rapt(np.asarray(x, dtype=np.float32) * (2 ** 15), fs, int(size_stepS), min=60, max=350,
                          voice_bias=-0.2, otype="f0")
    return F0, fs / (overlap * size_frameS), size_stepS

def hc_AM_spectrogram(path, w, s):       # features/module_spectrogram.get_AM_spectrogram (Hilbert + median filter)
    fs, sig = wavio.read(path); sig = sig[:, 1] if sig.ndim == 2 else sig
    sig = sig / max(abs(sig)); env = np.abs(hilbert(sig)); env = median_filter(env, size=501, mode="nearest")
    return spectrogramarray(env / np.max(env), fs, amspecfreqmin, amspecfreqmax, spectrumpower, w, s)
def hc_FM_spectrogram(path, w, s):
    f0, fr, _ = f0estimate_rapt(path, 16000); f0 = median_filter(f0, size=101, mode="nearest")
    return spectrogramarray(f0, fr, fmspecfreqmin, fmspecfreqmax, spectrumpower, w, s)
def nb_AM_spectrogram(path, w, s):       # notebook cell 21: rectified signal, NO Hilbert / median filter
    fs, sig = wavio.read(path); sig = sig[:, 1] if sig.ndim == 2 else sig
    return spectrogramarray_v1(sig / max(abs(sig)), fs, amspecfreqmin, amspecfreqmax, spectrumpower, w, s)[0]
def nb_FM_spectrogram(path, w, s):       # notebook cell 21: RAPT F0, NO median filter
    f0, fr, _ = f0estimate_rapt(path, 16000)
    return spectrogramarray_v1(f0, fr, fmspecfreqmin, fmspecfreqmax, spectrumpower, w, s)[0]

def variance_feats(mag, fre, n=N_RFORM):  # features/get_am_fm_spectrogram_feats.get_am_fm_variance_feats (one envelope)
    m = mag[~np.all(mag == 0, axis=1)][:, 1:]; f = fre[:, 1:][0]; RF = []
    for x in range(len(m)):
        pk, _ = find_peaks(m[x]); fq, mg = f[pk], m[x][pk]
        if pk.shape[0] >= n: RF += [fq[np.argsort(mg)[::-1][:n]]]
    v = np.var(np.array(RF), axis=0)
    if np.ndim(v) == 0: v = np.full(n, np.nan)   # no slice with >= n peaks: authors' code crashes here -> NaN
    return np.pad(v, (0, n - len(v)), constant_values=-1000.0) if len(v) < n else v
def dct_feats(mag, c):                   # get_am_fm_2ddct_feats (one envelope)
    m = mag[~np.all(mag == 0, axis=1)]
    if m.size == 0: return np.full(c * c, np.nan)      # all-zero (unvoiced) spectrogram -> NaN
    with np.errstate(divide="ignore"): a = np.log10(m[:, 1:])
    return dct(dct(a.T).T)[0:c, 0:c].flatten()

# ---------------------------------------------------------------- 4. per-file CPU work (handcrafted + ViT images)
(WORK / "hc").mkdir(exist_ok=True); (WORK / "img").mkdir(exist_ok=True)
def compute_deltas(spec):                # notebook cell 31
    return librosa.feature.delta(spec), librosa.feature.delta(spec, order=2)
def cpu_job(sid):
    warnings.filterwarnings("ignore")
    f = WORK / "hc" / f"{sid}.json"
    if RUN_HANDCRAFTED and sid in keep_hc and not f.exists():
        p = str(WORK / "hc_audio" / f"{sid}_combined.wav")
        am, amf = hc_AM_spectrogram(p, HC_WINDOW, HC_STRIDES); fm, fmf = hc_FM_spectrogram(p, HC_WINDOW, HC_STRIDES)
        row = {f"var_am_{i + 1}": v for i, v in enumerate(variance_feats(am, amf))}
        row.update({f"var_fm_{i + 1}": v for i, v in enumerate(variance_feats(fm, fmf))})
        for c in DCT_NUMS:
            row.update({f"dct{c}_am_{i + 1}": v for i, v in enumerate(dct_feats(am, c))})
            row.update({f"dct{c}_fm_{i + 1}": v for i, v in enumerate(dct_feats(fm, c))})
        f.write_text(json.dumps({k: (None if not np.isfinite(v) else float(v)) for k, v in row.items()}))
    g = WORK / "img" / f"{sid}.npz"
    if sid in keep_dl and not g.exists():   # notebook precompute_embeddings_v2 (specwindowsecs=3, specstrides=224)
        p = str(WORK / "dl_audio" / f"{sid}_adresso_concat.wav")
        wavf, sr = librosa.load(p, sr=16000)
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=wavf, sr=sr, n_fft=1024, hop_length=160, n_mels=256), ref=np.max)
        try: am = nb_AM_spectrogram(p, VIT_WINDOW, VIT_STRIDES).T
        except Exception: am = mel                                    # notebook fallback
        try: fm = nb_FM_spectrogram(p, VIT_WINDOW, VIT_STRIDES).T
        except Exception: fm = mel
        imgs = {}
        for k, spec in (("mel", mel), ("am", am), ("fm", fm)):
            d1, d2 = compute_deltas(np.asarray(spec, dtype=np.float32))
            ch = [resize(torch.tensor(np.asarray(x)).float().unsqueeze(0), size=(224, 224),
                         interpolation=InterpolationMode.BILINEAR) for x in (spec, d1, d2)]
            imgs[k] = torch.stack(ch).squeeze(1).numpy()             # [3, 224, 224]
        np.savez(g, **imgs)
    return sid

# ---------------------------------------------------------------- 5. GPU work: ASR + BERT (GPU0), ViT (GPU1)
def gpu0_asr_bert():
    (WORK / "asr").mkdir(exist_ok=True); out = WORK / "bert.npz"
    if out.exists(): return
    proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h")
    asr = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-960h").to(DEV0).eval()
    tok = BertTokenizer.from_pretrained("bert-base-uncased"); bert = BertModel.from_pretrained("bert-base-uncased").to(DEV0).eval()
    emb = {}; n_chunked = 0
    for sid in keep_dl:
        t = WORK / "asr" / f"{sid}.txt"
        if not t.exists():
            w, _ = librosa.load(WORK / "dl_audio" / f"{sid}_adresso_concat.wav", sr=16000)
            try:                                                   # notebook: whole file in one pass
                with torch.no_grad():
                    ids = asr(proc(w, sampling_rate=16000, return_tensors="pt", padding=True).input_values.to(DEV0)).logits.argmax(-1)
                text = proc.batch_decode(ids)[0].lower()
            except torch.cuda.OutOfMemoryError:                    # only if a file does not fit on the GPU
                torch.cuda.empty_cache(); n_chunked += 1; parts = []
                for s in range(0, len(w), 30 * 16000):
                    with torch.no_grad():
                        ids = asr(proc(w[s:s + 30 * 16000], sampling_rate=16000, return_tensors="pt").input_values.to(DEV0)).logits.argmax(-1)
                    parts.append(proc.batch_decode(ids)[0].lower())
                text = " ".join(parts)
            if len(text.split()) < 1: text = "ok"                  # notebook
            t.write_text(text)
        enc = tok(t.read_text(), padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(DEV0)
        with torch.no_grad():   # notebook: mean of last_hidden_state over all 64 positions (padding included)
            emb[sid] = torch.mean(bert(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state, dim=1).squeeze(0).cpu().numpy()
    np.savez(out, **emb); print(f"  [GPU0] ASR + BERT done ({n_chunked} files needed chunked ASR)", flush=True)

def gpu1_vit(imgs_ready):
    imgs_ready.wait()
    for name in VIT_MODELS:
        out = WORK / f"vit_{name.replace('.', '_')}.npz"
        if out.exists(): continue
        vit = timm.create_model(name, pretrained=True); vit.head = nn.Identity(); vit = vit.eval().to(DEV1)
        emb = {}
        for sid in keep_dl:
            z = np.load(WORK / "img" / f"{sid}.npz")
            with torch.no_grad():
                x = {k: z[k] for k in ("mel", "am", "fm")}
                x.update({c: np.stack([z["mel"][j], z["am"][j], z["fm"][j]]) for c, j in COMBOS.items()})   # cross-spectrogram
                emb.update({f"{sid}|{k}": vit(torch.tensor(x[k]).unsqueeze(0).float().to(DEV1)).squeeze(0).cpu().numpy()
                            for k in INPUTS})
        np.savez(out, **emb); del vit; print(f"  [GPU1] ViT {name} done", flush=True)

def _worker_init():
    torch.set_num_threads(1); warnings.filterwarnings("ignore")
t0 = time.time(); imgs_ready = threading.Event()
jobs = sorted(set(keep_hc) | set(keep_dl))
# Create the CPU pool BEFORE any CUDA work: forking after CUDA / BLAS threads are running can deadlock the workers.
pool = Pool(int(os.environ.get("RFA_WORKERS", min(4, os.cpu_count() or 1))), initializer=_worker_init)
async_res = pool.imap_unordered(cpu_job, jobs)
with ThreadPoolExecutor(2) as ex:
    f0 = ex.submit(gpu0_asr_bert); f1 = ex.submit(gpu1_vit, imgs_ready)
    for i, _ in enumerate(async_res, 1):
        if i % 20 == 0 or i == len(jobs):
            print(f"  [CPU] RFA features + spectrogram images {i}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pool.close(); pool.join()
    imgs_ready.set(); f0.result(); f1.result()
print(f"all features ready in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- 7. Table 2 (ViT-BERT): notebook training, exactly
bert = np.load(WORK / "bert.npz")
lab = meta.set_index("id")["dx"].map({"cn": 0, "ad": 1})                                   # HC = 0, Dementia = 1
class MultimodalDataset(Dataset):
    def __init__(s, ids, vit, k): s.ids, s.vit, s.k = ids, vit, k
    def __len__(s): return len(s.ids)
    def __getitem__(s, i):
        sid = s.ids[i]
        return sid, torch.tensor(s.vit[f"{sid}|{s.k}"]).float(), torch.tensor(bert[sid]).float(), torch.tensor(lab[sid], dtype=torch.long)
class PaperFC(nn.Module):                     # paper Sec. 3.2: concat (1536) -> FC with two neurons = 3074 params
    def __init__(s): super().__init__(); s.fc = nn.Linear(1536, 2)
    def forward(s, v, b): return Fnn.softmax(s.fc(torch.cat((v, b), dim=1)), dim=1), None, None, None
class MultimodalFeedForwardModel(nn.Module):  # notebook cell 29
    def __init__(s, num_classes=2, hidden_size=256):
        super().__init__(); s.vit_reduction = nn.Linear(768, hidden_size); s.bert_reduction = nn.Linear(768, hidden_size)
        s.vit_ff = nn.Linear(hidden_size, hidden_size); s.bert_ff = nn.Linear(hidden_size, hidden_size)
        s.fc = nn.Linear(2 * hidden_size, num_classes); s.dropout = nn.Dropout(0.5)
    def forward(s, v, b):
        vp = Fnn.relu(s.vit_ff(s.vit_reduction(v))); bp = Fnn.relu(s.bert_ff(s.bert_reduction(b)))
        c = s.dropout(torch.cat((vp, bp), dim=1)); return Fnn.softmax(s.fc(c), dim=1), vp, bp, c
def validate(model, loader, crit, dev):
    model.eval(); L, P = [], []
    with torch.no_grad():
        for _, v, b, y in loader:
            o, *_ = model(v.to(dev), b.to(dev)); P += o.argmax(1).cpu().tolist(); L += y.tolist()
    return {"accuracy": accuracy_score(L, P), "f1": f1_score(L, P, average="weighted")}
def run_vitbert(vit, k, head, dev=DEV0):
    train_ids = [s for s in keep_dl if s.startswith("adrso")]; test_ids = [s for s in keep_dl if s.startswith("adrsdt")]
    tr_ds = MultimodalDataset(train_ids, vit, k); te_loader = DataLoader(MultimodalDataset(test_ids, vit, k), batch_size=16, shuffle=False)
    make = PaperFC if head == "paper_fc" else MultimodalFeedForwardModel
    torch.manual_seed(42); torch.cuda.manual_seed_all(42); np.random.seed(42)              # notebook: SEED = 42, once
    out = {"as_coded": [], "best_epoch_copy": []}
    for SEED in VIT_SEEDS:
        coded, copies = [], []
        for tr_idx, dv_idx in KFold(n_splits=5, shuffle=True, random_state=SEED).split(train_ids):
            trl = DataLoader(Subset(tr_ds, tr_idx), batch_size=16, shuffle=True); dvl = DataLoader(Subset(tr_ds, dv_idx), batch_size=16, shuffle=False)
            model = make().to(dev); crit = nn.CrossEntropyLoss(weight=torch.FloatTensor([1.0, 2.05]).to(dev))
            opt = torch.optim.Adam(model.parameters(), lr=8e-5); best, ref, cp = 0.0, None, None
            for _ in range(100 if not SMOKE else 3):
                model.train()
                for _, v, b, y in trl:
                    opt.zero_grad(); o, *_ = model(v.to(dev), b.to(dev)); crit(o, y.to(dev)).backward(); opt.step()
                m = validate(model, dvl, crit, dev)
                if m["accuracy"] > best: best, ref, cp = m["accuracy"], model.state_dict(), copy.deepcopy(model.state_dict())
            ref = ref if ref is not None else model.state_dict(); cp = cp if cp is not None else copy.deepcopy(model.state_dict())
            coded.append({kk: vv.clone() for kk, vv in ref.items()}); copies.append(cp)      # ref == last epoch (notebook)
        for kind, states in (("as_coded", coded), ("best_epoch_copy", copies)):
            avg = make().to(dev); avg.load_state_dict({kk: torch.stack([s[kk].float() for s in states]).mean(0) for kk in states[0]})
            out[kind].append(validate(avg, te_loader, None, dev))
    return out
vit_rows = []
for vname, src in VIT_MODELS.items():
    vit = np.load(WORK / f"vit_{vname.replace('.', '_')}.npz")
    for k in INPUTS:
        for head in HEADS:
            res = run_vitbert(vit, k, head)
            for kind, runs in res.items():
                a = np.array([r["accuracy"] for r in runs]) * 100; f = np.array([r["f1"] for r in runs]) * 100
                vit_rows.append({"ViT": f"{vname} ({src})", "input": k.upper(), "head": head, "weights": kind,
                                 "acc mean": a.mean(), "acc std": a.std(), "F1w mean": f.mean(), "F1w std": f.std(),
                                 "per seed acc": np.round(a, 2).tolist()})
            print(f"[ViT-BERT] {src:14s} {k.upper():6s} {head:12s} as-coded acc={vit_rows[-2]['acc mean']:.2f}+/-{vit_rows[-2]['acc std']:.2f}", flush=True)


# ---------------------------------------------------------------- results
T2 = pd.DataFrame(vit_rows); T2.to_csv(WORK / "table2_cross_spectrogram_inputs.csv", index=False)
pd.set_option("display.width", 220)
print(f"\n===== TABLE 2 - ViT-BERT, cross-spectrogram inputs ({len([s for s in keep_dl if s.startswith('adrsdt')])} test speakers, seeds {VIT_SEEDS}) =====")
print(T2.round(2).to_string(index=False))
print("paper: Mel 73.33 +/- 0.67 acc / 72.98 F1, FM 71.43 +/- 0.10 / 71.10, AM 74.29 +/- 0.23 / 74.06")
