import numpy as np
import re
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from fuzzywuzzy import fuzz
import distance


# ---------------- PREPROCESS ---------------- #

def preprocess(q):

    q = str(q).lower().strip()

    q = q.replace('%', ' percent')
    q = q.replace('$', ' dollar ')
    q = q.replace('₹', ' rupee ')
    q = q.replace('€', ' euro ')
    q = q.replace('@', ' at ')

    q = q.replace('[math]', '')

    q = re.sub(r'\W', ' ', q)

    q = BeautifulSoup(q, "html.parser").get_text()

    return q


# ---------------- BASIC FEATURES ---------------- #

def common_words(q1,q2):
    w1 = set(q1.split())
    w2 = set(q2.split())
    return len(w1 & w2)


def total_words(q1,q2):
    w1 = set(q1.split())
    w2 = set(q2.split())
    return len(w1) + len(w2)


# ---------------- TOKEN FEATURES ---------------- #

def fetch_token_features(q1,q2):

    SAFE_DIV = 0.0001
    STOP_WORDS = stopwords.words("english")

    token_features = [0.0]*8

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return token_features

    q1_words = set([word for word in q1_tokens if word not in STOP_WORDS])
    q2_words = set([word for word in q2_tokens if word not in STOP_WORDS])

    q1_stops = set([word for word in q1_tokens if word in STOP_WORDS])
    q2_stops = set([word for word in q2_tokens if word in STOP_WORDS])

    common_word_count = len(q1_words.intersection(q2_words))
    common_stop_count = len(q1_stops.intersection(q2_stops))
    common_token_count = len(set(q1_tokens).intersection(set(q2_tokens)))

    token_features[0] = common_word_count / (min(len(q1_words), len(q2_words)) + SAFE_DIV)
    token_features[1] = common_word_count / (max(len(q1_words), len(q2_words)) + SAFE_DIV)
    token_features[2] = common_stop_count / (min(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    token_features[3] = common_stop_count / (max(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    token_features[4] = common_token_count / (min(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)
    token_features[5] = common_token_count / (max(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)

    token_features[6] = int(q1_tokens[-1] == q2_tokens[-1])
    token_features[7] = int(q1_tokens[0] == q2_tokens[0])

    return token_features


# ---------------- LENGTH FEATURES ---------------- #

def fetch_length_features(q1,q2):

    length_features = [0.0]*3

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return length_features

    length_features[0] = abs(len(q1_tokens) - len(q2_tokens))

    length_features[1] = (len(q1_tokens) + len(q2_tokens))/2

    strs = list(distance.lcsubstrings(q1, q2))

    length_features[2] = len(strs[0]) / (min(len(q1), len(q2)) + 1)

    return length_features


# ---------------- FUZZY FEATURES ---------------- #

def fetch_fuzzy_features(q1,q2):

    fuzzy_features = [0.0]*4

    fuzzy_features[0] = fuzz.QRatio(q1,q2)
    fuzzy_features[1] = fuzz.partial_ratio(q1,q2)
    fuzzy_features[2] = fuzz.token_sort_ratio(q1,q2)
    fuzzy_features[3] = fuzz.token_set_ratio(q1,q2)

    return fuzzy_features


# ---------------- FINAL FEATURE CREATOR ---------------- #

def query_point_creator(q1,q2,cv):

    input_query = []

    q1 = preprocess(q1)
    q2 = preprocess(q2)

    input_query.append(len(q1))
    input_query.append(len(q2))

    input_query.append(len(q1.split()))
    input_query.append(len(q2.split()))

    input_query.append(common_words(q1,q2))
    input_query.append(total_words(q1,q2))

    input_query.append(round(common_words(q1,q2)/total_words(q1,q2),2))

    token_features = fetch_token_features(q1,q2)
    input_query.extend(token_features)

    length_features = fetch_length_features(q1,q2)
    input_query.extend(length_features)

    fuzzy_features = fetch_fuzzy_features(q1,q2)
    input_query.extend(fuzzy_features)

    q1_bow = cv.transform([q1]).toarray()
    q2_bow = cv.transform([q2]).toarray()

    return np.hstack((np.array(input_query).reshape(1,22),q1_bow,q2_bow))