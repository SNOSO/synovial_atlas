"""Copy the COMET channels phase2/comet_table.py needs from a slow share, at one pyramid level.

    python phase2/comet_fetch.py --tiff <share>/<run>.tiff --jobfile <share>/jobfile.xml \
        --level 1 --out <slide>/comet_level1

Each channel's tiles at one level sit back to back in the file, so one sequential read per
channel moves them at the share's full speed, where tile by tile reads over a VPN crawl.
Partial files resume and a dropped connection is retried, so rerun it after an interruption.
Pause other transfers from the same share first: they take nearly all of a VPN link.

Writes ch<NN>_L<level>.raw per channel and manifest.json, for comet_table.py --raw-dir.
--extra copies more channels by their jobfile name (e.g. HuC5) next to the ones already there.
"""
import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import comet  # noqa: E402

CHUNK = 16 << 20


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiff", required=True)
    ap.add_argument("--jobfile", required=True)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--all-markers", action="store_true")
    ap.add_argument("--extra", default="", help="comma separated jobfile channel names to copy as well, e.g. HuC5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mpath = os.path.join(args.out, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {"tiff": args.tiff, "channels": {}}
    if os.path.basename(manifest["tiff"]) != os.path.basename(args.tiff):
        sys.exit(f"{args.out} holds channels of {os.path.basename(manifest['tiff'])}; use another --out")
    manifest["tiff"] = args.tiff                # the share may be mounted under another path now

    chans = comet.jobfile_channels(args.jobfile)
    dapi, af, markers = comet.pick_channels(chans, args.all_markers)
    by_name = dict(zip(chans["name"], chans["channel"]))
    extra = [n.strip() for n in args.extra.split(",") if n.strip()]
    unknown = [n for n in extra if n not in by_name]
    if unknown:
        sys.exit(f"channels {unknown} not in the jobfile; it has {chans['name'].tolist()}")
    read = list(dict.fromkeys([dapi] + sorted(af["channel"]) + [by_name[n] for n in markers.values()]
                              + [by_name[n] for n in extra]))
    lv = str(args.level)

    if "full_um_per_px" not in manifest:
        import tifffile
        with tifffile.TiffFile(args.tiff) as tf:
            root = ET.fromstring(tf.pages.first.description)
        px = next(e for e in root.iter() if e.tag.endswith("Pixels"))
        manifest["full_um_per_px"] = float(px.get("PhysicalSizeX"))
    for c in read:                              # tile layouts: a few small reads per channel
        entry = manifest["channels"].setdefault(str(c), {})
        if lv not in entry:
            off, shape, tile = comet.level_layout(args.tiff, c, args.level)
            th, tw = tile
            nbytes = -(-shape[0] // th) * -(-shape[1] // tw) * th * tw * 2
            entry[lv] = {"offset": off, "nbytes": nbytes, "shape": list(shape), "tile": list(tile),
                         "file": f"ch{c:02d}_L{lv}.raw", "name": chans.set_index("channel").loc[c, "name"]}
            json.dump(manifest, open(mpath, "w"), indent=1)
            log(f"layout of channel {c} ({entry[lv]['name']})")

    t0, moved = time.time(), 0
    for c in read:
        e = manifest["channels"][str(c)][lv]
        dst = os.path.join(args.out, e["file"])
        done = 0
        while done < e["nbytes"]:
            done = os.path.getsize(dst) if os.path.exists(dst) else 0   # resume from what is on disk
            if done >= e["nbytes"]:
                break
            try:
                with open(args.tiff, "rb", buffering=0) as src, open(dst, "ab") as out:
                    src.seek(e["offset"] + done)
                    while done < e["nbytes"]:
                        buf = src.read(min(CHUNK, e["nbytes"] - done))
                        if not buf:
                            raise OSError("short read")
                        out.write(buf)
                        done += len(buf)
                        moved += len(buf)
                        if done % (256 << 20) < CHUNK:
                            log(f"{e['name']}: {done / 1e9:.2f} of {e['nbytes'] / 1e9:.2f} GB, "
                                f"{moved / max(time.time() - t0, 1e-9) / 1e6:.1f} MB/s")
            except OSError as err:
                log(f"{e['name']}: read error ({err}), retrying in 30 s")
                time.sleep(30)
        log(f"{e['name']} complete")
    log(f"all {len(read)} channels in {args.out}")


if __name__ == "__main__":
    main()
