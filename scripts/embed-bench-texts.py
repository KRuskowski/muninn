#!/usr/bin/env python3
"""Benchmark texts for muninn-embed: deterministic pseudo-English, 256
short (~40 tokens) and 256 long (~390 tokens) texts, written as
`{"short": [...], "long": [...]}` to the file named by the argument."""
import json, random, sys

random.seed(51)
words = ("the a of to and in is for on that with as by it at from this be "
  "are or an was which data search vector index query database text model "
  "embedding semantic keyword hybrid document collection memory disk write "
  "read segment merge graph neighbour fast slow agent note chat transcript "
  "retrieval meaning result score filter field payload engine thread batch "
  "latency throughput server client request response cache file log replay "
  "network machine learning token sentence paragraph summary question answer "
  "system user report error warning value number time day week project team "
  "schema format version release change feature bug fix test benchmark").split()
def text(n):
  out = []
  while len(out) < n:
    s = [random.choice(words) for _ in range(random.randint(6, 14))]
    s[0] = s[0].capitalize()
    out.extend(s[:-1] + [s[-1] + "."])
  return " ".join(out[:n])
json.dump({"short": [text(32) for _ in range(256)],
           "long": [text(330) for _ in range(256)]}, open(sys.argv[1], "w"))
