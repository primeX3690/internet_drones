"""Convert a real AIS (or AIS + SAR-detection) export into the simulator format: mmsi,time_utc,lat,lon,type,dark.
Examples:
  python convert_ais.py in.csv out.csv --mmsi MMSI --time BaseDateTime --lat LAT --lon LON --type VesselType
  python convert_ais.py ais.csv out.csv ... --dark-file sar_detections.csv --dark-time detect_timestamp --dark-lat lat --dark-lon lon
Rows outside 7.5-12 N, 68-77.5 E are dropped. Numeric AIS ship-type codes are mapped: 30-39 fishing/tug etc -> see TYPE_CODES, 70-79 cargo, 80-89 tanker, 60-69 passenger.
Dark detections (no MMSI) get synthetic ids D0001.. (associate detections into tracks first if you can; the loader allows 12 h gaps for dark ships)."""
import csv, sys, argparse, datetime as dt
TYPE_CODES = {range(30, 31): "fishing", range(31, 40): "other", range(60, 70): "passenger", range(70, 90): "cargo"}
def tname(v):
    try: c = int(float(v))
    except ValueError: return str(v).strip().lower() or "other"
    for r, n in TYPE_CODES.items():
        if c in r: return n
    return "other"
def norm_time(s):
    s = str(s).strip().replace("Z", "")
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"):
        try: return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError: pass
    try: return dt.datetime.utcfromtimestamp(float(s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError: return None
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
    for a, d in (("mmsi", "mmsi"), ("time", "time_utc"), ("lat", "lat"), ("lon", "lon"), ("type", "type")): ap.add_argument("--" + a, default=d)
    ap.add_argument("--dark-file"); ap.add_argument("--dark-time", default="time_utc"); ap.add_argument("--dark-lat", default="lat"); ap.add_argument("--dark-lon", default="lon"); A = ap.parse_args(); n = 0
    with open(A.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mmsi", "time_utc", "lat", "lon", "type", "dark"])
        for r in csv.DictReader(open(A.inp)):
            try: la, lo = float(r[A.lat]), float(r[A.lon]); t = norm_time(r[A.time])
            except (ValueError, KeyError): continue
            if t and 7.5 <= la <= 12 and 68 <= lo <= 77.5: w.writerow([r[A.mmsi], t, la, lo, tname(r.get(A.type, "")), 0]); n += 1
        if A.dark_file:
            for i, r in enumerate(csv.DictReader(open(A.dark_file))):
                try: la, lo = float(r[A.dark_lat]), float(r[A.dark_lon]); t = norm_time(r[A.dark_time])
                except (ValueError, KeyError): continue
                if t and 7.5 <= la <= 12 and 68 <= lo <= 77.5: w.writerow(["D%05d" % i, t, la, lo, "unknown", 1]); n += 1
    print("wrote", A.out, n, "rows")
