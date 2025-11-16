import os
import pickle
from config import DB_PATH

def save_db(data):
    pickle.dump(data, open(DB_PATH, "wb"))

def load_db():
    if not os.path.exists(DB_PATH):
        return None
    return pickle.load(open(DB_PATH, "rb"))
