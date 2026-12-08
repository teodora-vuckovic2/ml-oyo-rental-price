import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "price"

# kolone koje se izbacuju
DROPPED_COLUMNS = ["availability_30", "number_of_reviews", "review_scores_rating", "review_scores_checkin",
                   "review_scores_communication", "review_scores_location", "review_scores_value",
                   "has_availability"]

# kolone koje model koristi, po grupama
NUM_FEATURES = ["accommodates", "bathrooms", "bedrooms", "beds", "guests_included",
                "host_listings_count", "calculated_host_listings_count", "maximum_nights"]
COORD_FEATURES = ["latitude", "longitude"]
BINARY_FEATURES = ["host_is_superhost", "instant_bookable"]
CAT_FEATURES = ["property_type", "room_type", "bed_type", "cancellation_policy"]
FEATURES = NUM_FEATURES + COORD_FEATURES + BINARY_FEATURES + CAT_FEATURES + ["amenities"]


# učitavanje oba csv fajla i spajanje
def load_raw(data_dir="data"):
    df = pd.read_csv(f"{data_dir}/rating_features.csv")
    cene = pd.read_csv(f"{data_dir}/rental_price.csv")
    assert len(df) == len(cene), "fajlovi nemaju isti broj redova"
    df["price"] = cene["price"]
    return df


# čišćenje: cena -> broj, t/f u 1/0, kraći nazivi koordinata
def clean(df):
    df = df.rename(columns={"latitude(North)": "latitude", "longitude(East)": "longitude"})
    df["price"] = df["price"].str.replace("$", "").str.replace(",", "").astype(float)
    for kolona in ["host_is_superhost", "instant_bookable", "has_availability"]:
        df[kolona] = df[kolona].map({"t": 1.0, "f": 0.0})
    return df


# '{TV,"Wireless Internet",Kitchen}' -> ['TV', 'Wireless Internet', 'Kitchen']
def parse_amenities(tekst):
    delovi = tekst.strip("{}").replace('"', "").split(",")
    return [d.strip() for d in delovi if d.strip()]


# isto kao parse_amenities, ali sa prefiksom am_ za lakše prepoznavanje
def amenity_tokens(tekst):
    return ["am_" + s for s in parse_amenities(tekst)]


# broj sadržaja u svakom oglasu
def count_amenities(X):
    return X.iloc[:, 0].apply(lambda tekst: len(parse_amenities(tekst))).to_frame()


# prvi korak Pipeline-a - sve izmene na jednom mestu
def build_preprocessor():
    brojcane = make_pipeline(SimpleImputer(strategy="median"),
                             FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                             StandardScaler())
    kategoricke = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                              sparse_output=False))
    sadrzaji = CountVectorizer(tokenizer=amenity_tokens, token_pattern=None, lowercase=False,
                               binary=True, min_df=0.01)
    broj_sadrzaja = make_pipeline(FunctionTransformer(count_amenities,
                                                      feature_names_out=lambda *_: ["n_amenities"]),
                                  StandardScaler())
    return ColumnTransformer([
        ("num", brojcane, NUM_FEATURES),
        ("coord", StandardScaler(), COORD_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
        ("cat", kategoricke, CAT_FEATURES),
        ("amen", sadrzaji, "amenities"),
        ("n_amen", broj_sadrzaja, ["amenities"]),
    ], verbose_feature_names_out=False, sparse_threshold=0)


# učitava trening i test skup sačuvane u fazi pripreme podataka
def load_split(data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    return train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
