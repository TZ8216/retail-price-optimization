import io
import json
import pandas as pd
import requests
from bs4 import BeautifulSoup


class DataCleaner:
    def __init__(self, data: pd.DataFrame = None, col_name: str = None):
        self.data = data.copy() if data is not None else pd.DataFrame()
        self.col_name = col_name

    def data_cleaning(self, col_name: str = None) -> pd.DataFrame:
        target_col = col_name or self.col_name
        if target_col is None:
            raise ValueError("Please specify a column name to clean.")
        self.data = self.data.dropna(subset=[target_col]).reset_index(drop=True)
        return self.data

    def __repr__(self) -> str:
        if self.data is None or self.data.empty:
            return f"{self.__class__.__name__}(empty)"
        return f"{self.__class__.__name__}(rows={len(self.data)}, cols={list(self.data.columns)})"


class WebScraping(DataCleaner):
    def __init__(self, base_url: str, data: pd.DataFrame = None, col_name: str = None):
        super().__init__(data=data, col_name=col_name)
        self.base_url = base_url.rstrip("/")
        self.headers = {"Accept": "application/json"}

    def fetch_table(self, endpoint: str) -> pd.DataFrame:
        url = f"{self.base_url}/{endpoint}?limit=0"
        r = requests.get(url, headers=self.headers)
        r.raise_for_status()
        payload = r.json()
        self.data = pd.DataFrame(payload[endpoint])
        return self.data


class HtmlParser(DataCleaner):  
    def __init__(self, html_url: str = None, data: pd.DataFrame = None, col_name: str = None):
        super().__init__(data=data, col_name=col_name)
        self.html_url = html_url

    def from_html(self, source: str = None, table_index: int = 0, match: str = ".+") -> pd.DataFrame:
        target_source = source or self.html_url
        if not target_source:
            raise ValueError("Please provide an HTML string, file path, or URL.")

        stripped = target_source.strip()
        target = io.StringIO(stripped) if stripped.startswith("<") else stripped
        tables = pd.read_html(target, match=match)
        if not tables:
            raise ValueError("No HTML <table> found in the provided source.")

        self.data = tables[table_index]
        return self.data

    def parse_table_dict(self, html: str) -> dict:
        soup = BeautifulSoup(html, "html.parser")
        headers = [th.get_text(strip=True) for th in soup.find_all("th")]
        cells = [td.get_text(strip=True) for td in soup.find_all("td")]
        return dict(zip(headers, cells))

if __name__ == "__main__":

    loader = WebScraping(base_url="https://dummyjson.com")
    products_df = loader.fetch_table("products")
    users_df = loader.fetch_table("users")
    print(len(products_df))
    print(len(users_df))
