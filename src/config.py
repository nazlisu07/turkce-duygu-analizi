"""Ortak ayarlar."""

BASE_MODEL = "dbmdz/bert-base-turkish-cased"  # BERTurk
DATASET_NAME = "fthbrmnby/turkish_product_reviews"  # ~235K e-ticaret ürün yorumu (0: olumsuz, 1: olumlu)
TEXT_COLUMN = "sentence"
LABEL_COLUMN = "sentiment"

ID2LABEL = {0: "olumsuz", 1: "olumlu"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

MAX_LENGTH = 128
SEED = 42
