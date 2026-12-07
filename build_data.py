"""Build the sample caches in data/processed/ from the raw data in data/.

    python build_data.py            # all intersections used in the paper (takes a few minutes)
"""
import argparse
import time

from t2g import data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=int, default=5, help='number of past cycles (aggregated features)')
    ap.add_argument('--p', type=int, default=5, help='number of past seconds (instantaneous features); must equal h')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)

    jobs = [('pneuma', t) for t in data.SOURCE_TLS + [data.PNEUMA_TARGET]] + [('zurich', 'zurich'), ('hamburg', data.HAMBURG_TARGET)]
    for dataset, name in jobs:
        path = data.cache_path(dataset, name, a.h, a.p)
        if path.exists() and not a.overwrite:
            print(f'[skip] {path}')
            continue
        t0 = time.time()
        data.build_cache(dataset, name, a.h, a.p)
        print(f'[done] {path} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
