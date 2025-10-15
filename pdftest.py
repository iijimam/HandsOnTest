# docling_embed_parallel.py
import os, json, time, math, sys, tempfile, traceback, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm
from pypdf import PdfReader, PdfWriter

from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

import tiktoken
from openai import OpenAI
from openai._exceptions import RateLimitError, APIError, APIStatusError

# ========= ユーザ設定 =========
PDF_PATH = r"C:\WorkSpace\HandsOnTest\InterSystemsSQL編_演習補足-VSCode版.pdf"
PARTS = 4                         # 分割数（CPUコア数の1～4あたりから）
OUTPUT_JSONL = r"C:\WorkSpace\HandsOnTest\chunks.jsonl"
EMBED_MODEL = "text-embedding-3-small"   # 品質重視は "text-embedding-3-large"
BATCH = 200                      # 埋め込みのバッチ数（100～300推奨）
MAX_RETRY = 5
# OpenAI APIキー（環境変数で設定推奨： setx OPENAI_API_KEY "sk-xxxx"）
API_KEY = os.getenv("OPENAI_API_KEY") or ""  # ←必要に応じて直書き

# ========= ユーティリティ =========
def split_pdf(pdf_path: Path, parts: int, tmpdir: Path) -> list[Path]:
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    part_size = (total_pages + parts - 1) // parts
    files = []
    for p in range(parts):
        start = p * part_size
        end = min((p + 1) * part_size, total_pages)
        if start >= end:
            break
        w = PdfWriter()
        for i in range(start, end):
            w.add_page(reader.pages[i])
        part_path = tmpdir / f"part_{p+1}_p{start+1}-{end}.pdf"
        with open(part_path, "wb") as f:
            w.write(f)
        files.append(part_path)
    return files

def build_converter():
    opts = PdfPipelineOptions()
    # 速度優先：画像生成OFF
    opts.generate_page_images = False
    opts.generate_picture_images = False
    opts.images_scale = 1.0
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )

def convert_one(part_pdf: Path):
    conv = build_converter()
    res = conv.convert(str(part_pdf))
    return res.document

def safe_get_page(ch) -> int | None:
    # Docling/Chunker の版差吸収
    for attr, key in [
        ("provenance", "page_no"),
        ("provenance", "page"),
        ("prov", "page_no"),
        ("prov", "page"),
        ("meta", "page_no"),
        ("meta", "page"),
        ("source", "page_no"),
        ("source", "page"),
    ]:
        obj = getattr(ch, attr, None)
        if obj is not None:
            val = getattr(obj, key, None)
            if val is not None:
                try:
                    return int(val)
                except Exception:
                    return None
    for attr in ["spans", "locations", "locs"]:
        arr = getattr(ch, attr, None)
        if isinstance(arr, (list, tuple)) and arr:
            head = arr[0]
            for key in ["page_no", "page"]:
                val = getattr(head, key, None) if hasattr(head, key) else head.get(key) if isinstance(head, dict) else None
                if val is not None:
                    try:
                        return int(val)
                    except Exception:
                        return None
    return None

def chunk_doc(doc, enc, tokenizer, file_stem: str, part_index: int) -> list[dict]:
    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
    rows = []
    for idx, ch in enumerate(chunker.chunk(dl_doc=doc)):
        text_ctx = chunker.contextualize(ch)  # 見出しベースで文脈付与
        rows.append({
            "chunk_id": f"{file_stem}-part{part_index}-{idx}",
            "page_no": safe_get_page(ch),
            "text": text_ctx,
            "token_count": len(enc.encode(text_ctx)),
        })
    return rows

def backoff_sleep(attempt: int):
    # 2^n ～ 2^(n+1) のランダム秒
    base = 2 ** attempt
    time.sleep(base + random.random() * base)

def embed_texts_openai(texts: list[str], model: str, batch_size: int, client: OpenAI) -> list[list[float]]:
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding", unit="batch"):
        batch = texts[i:i+batch_size]
        # リトライ付き
        for attempt in range(MAX_RETRY):
            try:
                resp = client.embeddings.create(model=model, input=batch)
                embeddings.extend([d.embedding for d in resp.data])
                break
            except (RateLimitError, APIError, APIStatusError) as e:
                if attempt < MAX_RETRY - 1:
                    backoff_sleep(attempt)
                    continue
                else:
                    print("Embedding failed after retries:", repr(e))
                    raise
    return embeddings

def main():
    t0 = time.time()
    pdf = Path(PDF_PATH)
    out_jsonl = Path(OUTPUT_JSONL)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # OpenAI client
    if not API_KEY or not API_KEY.startswith("sk-"):
        print("⚠ OpenAI APIキーが設定されていません。環境変数 OPENAI_API_KEY を設定してください。")
    client = OpenAI(api_key=API_KEY)

    # PDFを分割
    tmpdir = Path(tempfile.mkdtemp(prefix="pdf_parts_"))
    part_files = split_pdf(pdf, PARTS, tmpdir)
    print("Created parts:", [p.name for p in part_files])

    # 並列でDocling変換
    docs = []
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=min(PARTS, os.cpu_count() or 2)) as ex:
        futs = [ex.submit(convert_one, p) for p in part_files]
        for fu in tqdm(as_completed(futs), total=len(futs), desc="Docling convert (parallel)"):
            docs.append(fu.result())
    print(f"Docling convert time: {time.time()-t1:.1f}s")

    # チャンク化（OpenAIトークナイザを使って上限意識）
    enc = tiktoken.encoding_for_model(EMBED_MODEL)
    tokenizer = OpenAITokenizer(tokenizer=enc, max_tokens=8191)

    all_rows = []
    file_stem = pdf.stem
    for pi, doc in enumerate(docs, start=1):
        rows = chunk_doc(doc, enc, tokenizer, file_stem, pi)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    print("Total chunks:", len(df), "  mean tokens:", round(df["token_count"].mean(), 1))

    # 埋め込み（テキスト→OpenAI）
    texts = df["text"].tolist()
    t2 = time.time()
    embeds = embed_texts_openai(texts, EMBED_MODEL, BATCH, client)
    print(f"Embedding time: {time.time()-t2:.1f}s")

    df["embedding"] = embeds

    # JSONLへ保存（1行1チャンク）
    with out_jsonl.open("w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            f.write(json.dumps({
                "chunk_id": r["chunk_id"],
                "page_no": int(r["page_no"]) if pd.notna(r["page_no"]) and r["page_no"] is not None else None,
                "text": r["text"],
                "token_count": int(r["token_count"]),
                "embedding": r["embedding"],
            }, ensure_ascii=False) + "\n")

    print("✅ Done:", out_jsonl)
    print(f"Total elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        sys.exit(1)
