"""Run on YOUR machine (needs internet). Downloads hourly reanalysis for one point from the Open-Meteo ERA5 archive (free, no key, non-commercial use) and writes the CSV
that theater.py (era5=...) and real_forcing.py read: time, wind_speed_100m (m/s), wind_direction_100m (deg, blows FROM), shortwave_radiation (W/m2), cloud_cover (%).
Usage: python download_era5.py 9.5 72.0 2015 2024 era5_theatre.csv      (lat lon first_year last_year outfile)
Retries with back-off on rate limits; saves each finished year, so a rerun resumes. NOTE: this script could not be executed in the build sandbox (no internet) -
the response parsing was tested against a mock reply of the documented JSON layout only."""
import sys, json, time, csv, os, urllib.request, urllib.error
def fetch_year(lat, lon, y, tries=6):
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=%d-01-01&end_date=%d-12-31"
           "&hourly=wind_speed_100m,wind_direction_100m,shortwave_radiation,cloud_cover&wind_speed_unit=ms&timezone=UTC") % (lat, lon, y, y)
    for k in range(tries):
        try: return json.load(urllib.request.urlopen(url, timeout=180))["hourly"]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            wait = 20*(k + 1); print("  year", y, "attempt", k + 1, "failed (%s); waiting %d s" % (e, wait)); time.sleep(wait)
    raise SystemExit("giving up on year %d - rerun later (finished years are kept)" % y)
def rows_from(d): return [[t, d["wind_speed_100m"][i], d["wind_direction_100m"][i], d["shortwave_radiation"][i], d["cloud_cover"][i]] for i, t in enumerate(d["time"])]
if __name__ == "__main__":
    lat, lon, y0, y1, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; cache = out + ".parts"; os.makedirs(cache, exist_ok=True); allrows = []
    for y in range(y0, y1 + 1):
        p = os.path.join(cache, "%d.json" % y)
        if os.path.exists(p): d = json.load(open(p))
        else: d = fetch_year(lat, lon, y); json.dump(d, open(p, "w")); time.sleep(3)
        allrows += rows_from(d); print("year", y, len(d["time"]), "hours")
    with open(out, "w", newline="") as f: w = csv.writer(f); w.writerow(["time", "wind_speed_100m", "wind_direction_100m", "shortwave_radiation", "cloud_cover"]); w.writerows(allrows)
    print("saved", out, len(allrows), "rows (leap days are dropped by the loader)")
