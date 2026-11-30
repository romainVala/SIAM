"""
Hugging Face download statistics of the SIAM model, kept over time.

Hugging Face only gives two numbers : downloads of the last 30 days and the total since the start
(downloadsAllTime), no daily history. So this script records the total once a day in a CSV file,
and plots the full usage curve from it.

Record : done every day by the GitHub Action .github/workflows/hf_download_stats.yml (CSV on the "stats"
branch of the repo). Or by hand / from your own crontab (no token needed) :
    python scripts/hf_download_stats.py record
    # crontab -e  ->  every day at 8:00
    0 8 * * * /path/to/python /path/to/SIAM/scripts/hf_download_stats.py record >> ~/siam_hf_stats.log 2>&1

Show the current numbers / plot the curves (needs matplotlib) :
    git fetch origin stats && git show origin/stats:hf_downloads.csv > hf_downloads.csv   # data of the Action
    python scripts/hf_download_stats.py plot --csv hf_downloads.csv --window 7
    python scripts/hf_download_stats.py show
    python scripts/hf_download_stats.py plot --window 7            # 7 days moving average
    python scripts/hf_download_stats.py plot --window 30 -o usage.png

Default CSV : ~/siam_hf_downloads.csv (change it with --csv). Columns : date, downloads_all_time, downloads_30d
"""
import argparse
import csv
import datetime
import os

DEFAULT_REPO = 'RomainValabregue/siam-model-v04'
DEFAULT_CSV = os.path.join(os.path.expanduser('~'), 'siam_hf_downloads.csv')
FIELDS = ['date', 'downloads_all_time', 'downloads_30d']


def get_counts(repo):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, expand=['downloads', 'downloadsAllTime'])
    return info.downloads_all_time, info.downloads


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [{'date': datetime.date.fromisoformat(r['date']),
                 'downloads_all_time': int(r['downloads_all_time']),
                 'downloads_30d': int(r['downloads_30d'])} for r in csv.DictReader(f)]


def record(repo, path):
    total, last30 = get_counts(repo)
    today = datetime.date.today()
    rows = [r for r in read_csv(path) if r['date'] != today]  # one line per day (re-run = update)
    rows.append({'date': today, 'downloads_all_time': total, 'downloads_30d': last30})
    rows.sort(key=lambda r: r['date'])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, 'date': r['date'].isoformat()})
    print(f'{today} {repo} : total {total}, last 30 days {last30} -> {path}')


def daily_downloads(rows):
    """downloads per day from the recorded totals ; a gap of n days (missed cron run) is spread over the n days"""
    days, per_day = [], []
    for prev, cur in zip(rows[:-1], rows[1:]):
        n = (cur['date'] - prev['date']).days
        inc = max(cur['downloads_all_time'] - prev['downloads_all_time'], 0) / n
        for k in range(1, n + 1):
            days.append(prev['date'] + datetime.timedelta(days=k))
            per_day.append(inc)
    return days, per_day


def moving_average(values, window):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1):i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot(path, window, output):
    import matplotlib
    if output:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = read_csv(path)
    if len(rows) < 2:
        raise SystemExit(f'need at least 2 days in {path} (found {len(rows)}) : run "record" once a day')
    days, per_day = daily_downloads(rows)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    ax1.bar(days, per_day, color='lightgray', label='per day')
    ax1.plot(days, moving_average(per_day, window), color='C0', label=f'{window} days moving average')
    ax1.set_ylabel('downloads / day')
    ax1.legend()
    ax2.plot([r['date'] for r in rows], [r['downloads_all_time'] for r in rows], color='C1', marker='.')
    ax2.set_ylabel('total downloads')
    fig.suptitle(f'SIAM model downloads (Hugging Face, from {rows[0]["date"]})')
    fig.autofmt_xdate()
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150)
        print(f'saved {output}')
    else:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['record', 'show', 'plot'])
    parser.add_argument('--repo', default=DEFAULT_REPO)
    parser.add_argument('--csv', default=DEFAULT_CSV, help=f'stats file (default {DEFAULT_CSV})')
    parser.add_argument('--window', type=int, default=7, help='moving average, in days (plot)')
    parser.add_argument('-o', '--output', help='save the plot to this file instead of showing it')
    args = parser.parse_args()
    if args.action == 'record':
        record(args.repo, args.csv)
    elif args.action == 'show':
        total, last30 = get_counts(args.repo)
        print(f'{args.repo} : total {total}, last 30 days {last30}')
    else:
        plot(args.csv, max(args.window, 1), args.output)
