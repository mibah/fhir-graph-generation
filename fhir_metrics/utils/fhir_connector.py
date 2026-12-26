import os
from sqlalchemy import create_engine
from dotenv import load_dotenv

def get_engine():
    load_dotenv("./.envrc")
    METRICS_USER = os.environ["METRICS_USER"]
    METRICS_PASSWORD = os.environ["METRICS_PASSWORD"]
    METRICS_HOSTNAME = os.environ["METRICS_HOSTNAME"]
    METRICS_PORT = os.environ["METRICS_PORT"]
    METRICS_DB = os.environ["METRICS_DB"]

    engine = create_engine(
        f"postgresql://{METRICS_USER}:{METRICS_PASSWORD}@{METRICS_HOSTNAME}:{METRICS_PORT}/{METRICS_DB}"
    )
    return engine

