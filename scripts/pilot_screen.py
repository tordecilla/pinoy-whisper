"""Screen frozen training data locally. Save token IDs and training-only flags."""
from collections import Counter
import io
import wave
import numpy as np
from tokenizers import Tokenizer
from pilot_data import BASE, ROOT, TAR, manifest, text, save, hashlib


def main():
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    rows=manifest("train")
    encoded={}
    flags={}
    with TAR.open("rb",buffering=1024*1024) as src:
        for ix in range(0,len(rows),1024):
            chunk=rows[ix:ix+1024]
            refs=[" "+text(r) for r in chunk]
            ids=[obj.ids for obj in tok.encode_batch(refs,add_special_tokens=False)]
            decoded=tok.decode_batch(ids,skip_special_tokens=False)
            for r,ref,words,recovered in zip(chunk,refs,ids,decoded,strict=True):
                key=r["id"]
                tokens=[50259 if r["language"]=="eng" else 50348,50360,50364,*words,50257]
                if not ref.strip() or recovered!=ref or any(x>=50257 for x in words) or len(tokens)+1>448:
                    flags[key]="tokenization"
                    continue
                if any(c in ref for c in ("\ufffd","\x00","NOT_RECORDED")):
                    flags[key]="malformed reference"
                    continue
                src.seek(r["offset"])
                with wave.open(io.BytesIO(src.read(r["size"]))) as f:
                    raw=f.readframes(f.getnframes())
                if hashlib.sha256(raw).hexdigest()!=r["pcm_sha256"]:
                    raise ValueError("Audio digest mismatch")
                x=np.frombuffer(raw,dtype="<i2").astype(np.float32)
                if np.mean(x*x)<33**2:
                    flags[key]="low rms"
                elif np.count_nonzero(np.abs(x)>=32735)>.01*len(x):
                    flags[key]="clipping"
                else:
                    encoded[key]=tokens
            if ix%20480==0: print(ix,Counter(flags.values()),flush=True)
    print(len(encoded),Counter(flags.values()),max(map(len,encoded.values())))
    save(ROOT/"screened.json",flags)
    save(ROOT/"tokens.json",encoded)


if __name__=="__main__":
    main()
