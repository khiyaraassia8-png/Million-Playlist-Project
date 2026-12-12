"""Spark similarity functions for the Million Playlist project (Tasks 3 and 4).

Every function receives the tables it needs as parameters,
so this file can be imported from any notebook in notebooks/.
"""
from pyspark.sql import functions as F

def jaccard_col(a="a", b="b"):
    """Jaccard similarity between two array columns: |A ∩ B| / |A ∪ B| (0 if one set is empty)."""
    return F.when((F.size(a) == 0) | (F.size(b) == 0), 0.0) \
            .otherwise(F.size(F.array_intersect(a, b)) / F.size(F.array_union(a, b)))


def cosine_col(a="a", b="b"):
    """Cosine similarity between two array columns: |A ∩ B| / sqrt(|A| x |B|) (0 if one set is empty)."""
    return F.when((F.size(a) == 0) | (F.size(b) == 0), 0.0) \
            .otherwise(F.size(F.array_intersect(a, b)) / F.sqrt(F.size(a) * F.size(b)))

def build_sets(tracks):
    """Build both set tables from the long table (pid, track_uri).

    groupBy groups the rows by key (shuffle) and collect_set merges each group
    into a list without duplicates (reduce), like a Python set.
    Output: (t2p, p2t)
        t2p: track_uri -> pids        (playlists that contain the track)
        p2t: pid       -> track_uris  (tracks of the playlist)
    """
    t2p = tracks.groupBy("track_uri").agg(F.collect_set("pid").alias("pids"))         # track -> playlists
    p2t = tracks.groupBy("pid").agg(F.collect_set("track_uri").alias("track_uris"))   # playlist -> tracks
    return t2p, p2t

def _score_col(score):
    """Return the formula for score = "jaccard" or "cosine"."""
    if score == "jaccard":
        return jaccard_col()
    if score == "cosine":
        return cosine_col()
    raise ValueError(f'score must be "jaccard" or "cosine", not {score!r}')


def most_similar_tracks(track, tracks, t2p, k=5, score="jaccard", track_names=None):
    """The k tracks most similar to `track` (they appear in the same playlists).

    Only tracks that share at least one playlist are compared. Ties are broken by track_uri.
    Output: Spark DataFrame sorted from highest score:
        track_uri, [track_name, artist_name,] score. Empty if the track is unknown.
    """
    # 1. Playlists of the track: as one list (a) and one per row (target_pids)
    a = t2p.filter(F.col("track_uri") == track).select(F.col("pids").alias("a"))
    target_pids = tracks.filter(F.col("track_uri") == track).select("pid").distinct()

    # 2. Candidates: other tracks that appear in at least one of those playlists
    candidates = (tracks.join(target_pids, on="pid")
                  .select("track_uri")
                  .distinct()
                  .filter(F.col("track_uri") != track))

    # 3. Each candidate gets its own list (b) and the list of the track (a), then the score
    scored = (candidates.join(t2p, on="track_uri")
              .withColumnRenamed("pids", "b")
              .crossJoin(a)
              .withColumn("score", _score_col(score)))

    # 4. Highest score first (ties by URI), keep k, add names if given
    top = scored.orderBy(F.desc("score"), "track_uri").limit(k).select("track_uri", "score")
    if track_names is not None:
        top = (top.join(track_names, on="track_uri", how="left")
                  .select("track_uri", "track_name", "artist_name", "score"))
    return top.orderBy(F.desc("score"), "track_uri")

def most_similar_playlists(playlist, tracks, p2t, k=5, score="jaccard", playlist_names=None):
    """The k playlists most similar to `playlist` (they contain the same tracks).

    Mirror of most_similar_tracks. Ties are broken by pid.
    Output: Spark DataFrame sorted from highest score:
        pid, [name,] n_tracks, score. Empty if the playlist is unknown.
    """
    # 1. Tracks of the playlist: as one list (a) and one per row (target_tracks)
    a = p2t.filter(F.col("pid") == playlist).select(F.col("track_uris").alias("a"))
    target_tracks = tracks.filter(F.col("pid") == playlist).select("track_uri").distinct()

    # 2. Candidates: other playlists that contain at least one of those tracks
    candidates = (tracks.join(target_tracks, on="track_uri")
                  .select("pid")
                  .distinct()
                  .filter(F.col("pid") != playlist))

    # 3. Each candidate gets its own list (b) and the list of the playlist (a), then the score
    scored = (candidates.join(p2t, on="pid")
              .withColumnRenamed("track_uris", "b")
              .crossJoin(a)
              .withColumn("score", _score_col(score))
              .withColumn("n_tracks", F.size("b")))

    # 4. Highest score first (ties by pid), keep k, add names if given
    top = scored.orderBy(F.desc("score"), "pid").limit(k).select("pid", "n_tracks", "score")
    if playlist_names is not None:
        top = (top.join(playlist_names, on="pid", how="left")
                  .select("pid", "name", "n_tracks", "score"))
    return top.orderBy(F.desc("score"), "pid")


def pair_scores(sets, key_col, set_col, x, y):
    """Shared items, Jaccard and cosine between two items x and y of a set table.

    Tracks:    pair_scores(t2p, "track_uri", "pids", uri_1, uri_2)
    Playlists: pair_scores(p2t, "pid", "track_uris", pid_1, pid_2)
    Output: Row(shared, jaccard, cosine), or None if x or y is unknown.
    """
    # Row of x with its list renamed a, row of y with its list renamed b
    a = sets.filter(F.col(key_col) == x).select(F.col(set_col).alias("a"))
    b = sets.filter(F.col(key_col) == y).select(F.col(set_col).alias("b"))
    # Side by side -> one row with a and b -> shared count and both scores
    return (a.crossJoin(b)
             .select(F.size(F.array_intersect("a", "b")).alias("shared"),
                     jaccard_col().alias("jaccard"),
                     cosine_col().alias("cosine"))
             .first())

"""Spark similarity functions for the Million Playlist project (Tasks 3 and 4).

Every function receives the tables it needs as parameters,
so this file can be imported from any notebook in notebooks/.

Table names used below:
    tracks : long table, one row per (playlist, track) -> columns pid, track_uri
    t2p    : track -> set of playlists                 -> columns track_uri, pids
    p2t    : playlist -> set of tracks                 -> columns pid, track_uris
"""
import glob
import json
import os
import sys

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW_DIR = "../data/raw"
PROCESSED_DIR = "../data/processed"


def create_spark(memory="3g", shuffle_partitions=8, app_name="MPD"):
    """Create (or reuse) a local Spark session that works on a Windows laptop.

    memory: "3g" for an 8 GB laptop, "6g" for 16 GB or more.
    Also sets JAVA_HOME (Eclipse Temurin), PYSPARK_PYTHON and "localhost" as host
    (a computer name with an underscore breaks Spark). Call it before anything else.
    """
    if not os.environ.get("JAVA_HOME"):
        jdk_dirs = sorted(glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-*"))
        if jdk_dirs:
            os.environ["JAVA_HOME"] = jdk_dirs[-1]
            os.environ["PATH"] = jdk_dirs[-1] + r"\bin;" + os.environ["PATH"]
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_HOSTNAME", "localhost")

    return (SparkSession.builder
            .master("local[*]")                                   # local mode, all CPU cores
            .config("spark.driver.host", "localhost")             # avoid invalid computer names
            .config("spark.driver.bindAddress", "127.0.0.1")      # stay on this computer
            .config("spark.driver.memory", memory)
            .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
            .appName(app_name)
            .getOrCreate())


def sample_files(raw_dir=RAW_DIR, n=20):
    """Return n JSON slice files spread over the dataset (same rule as Task 1)."""
    files = sorted(glob.glob(os.path.join(raw_dir, "mpd.slice.*.json")))
    if not files:
        raise FileNotFoundError(f"No mpd.slice.*.json file in {os.path.abspath(raw_dir)}")
    step = max(1, len(files) // n)
    return files[::step][:n]


def convert_to_parquet(json_files, out_dir=os.path.join(PROCESSED_DIR, "tracks_parquet")):
    """Convert each JSON slice into one flat Parquet file (one row per playlist-track pair).

    Files that already exist are skipped. Written with pandas, not Spark
    (writing files with Spark on Windows needs winutils).
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for f in json_files:
        out = os.path.join(out_dir, os.path.basename(f).replace(".json", ".parquet"))
        if not os.path.exists(out):
            with open(f, encoding="utf-8") as fh:
                playlists = json.load(fh)["playlists"]
            pd.json_normalize(playlists, record_path="tracks", meta=["pid"]).to_parquet(out, index=False)
        paths.append(out)
    return sorted(paths)


def save_playlist_names(json_files, out_path=os.path.join(PROCESSED_DIR, "playlist_names.parquet")):
    """Save (pid, name) of every playlist to one small Parquet file (skipped if it exists).

    Names are only in the JSON; reading the JSON with Spark crashed Java on an 8 GB laptop.
    """
    if not os.path.exists(out_path):
        rows = []
        for f in json_files:
            with open(f, encoding="utf-8") as fh:
                for p in json.load(fh)["playlists"]:
                    rows.append((p["pid"], p["name"]))
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        pd.DataFrame(rows, columns=["pid", "name"]).to_parquet(out_path, index=False)
    return out_path


def prepare_data(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, n=20):
    """Prepare the n-file sample once. Output: (track Parquet files, playlist names file)."""
    json_files = sample_files(raw_dir, n)
    pq_files = convert_to_parquet(json_files, os.path.join(processed_dir, "tracks_parquet"))
    names_path = save_playlist_names(json_files, os.path.join(processed_dir, "playlist_names.parquet"))
    return pq_files, names_path


def load_tracks(spark, pq_files):
    """Long table (pid, track_uri). pq_files must be a list of files, not a folder (no winutils needed)."""
    return spark.read.parquet(*pq_files).select("pid", "track_uri")


def load_track_names(spark, pq_files):
    """Track URI -> title and artist, one row per track."""
    return (spark.read.parquet(*pq_files)
            .select("track_uri", "track_name", "artist_name")
            .dropDuplicates(["track_uri"]))


def load_playlist_names(spark, names_path):
    """Playlist id -> name, from the file written by save_playlist_names."""
    return spark.read.parquet(names_path)
