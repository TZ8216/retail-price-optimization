import pandas as pd

class PricingMetrics:
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()

    def table_join(self, other: pd.DataFrame, on: str = None, left_on: str = None, right_on: str = None, how: str = "left"):
        self.data = pd.merge(
            self.data, 
            other, 
            on=on, 
            left_on=left_on, 
            right_on=right_on, 
            how=how
        )
        return self.data

    def cost(self):
        category_cost_map = {
            "vehicle": 0.85,
            "motorcycle": 0.80,
            "smartphones": 0.75,
            "watches": 0.50,
            "beauty": 0.35
        }
        if "category" in self.data.columns:
            self.data["cost_ratio"] = self.data["category"].map(category_cost_map).fillna(0.60)
        else:
            self.data["cost_ratio"] = 0.60


        self.data["cost"] = self.data["price"] * self.data["cost_ratio"]
        return self.data

    def calculate_metrics(self):

        self.cost()

        self.data["conversion_rate"] = self.data["sales"] / self.data["visitors"].replace(0, pd.NA)
        self.data["profit_per_user"] = ((self.data["price"] - self.data["cost"])*self.data["conversion_rate"]).replace(0, pd.NA)
        
        return self.data

if __name__ == "__main__":
    sample_df = pd.DataFrame({
        "product_id": [1, 2],
        "category": ["smartphones", "beauty"],  
        "price": [100.0, 50.0],
        "sales": [20, 0],
        "visitors": [200, 100]
    })
    metrics = PricingMetrics(sample_df)
    print(metrics.calculate_metrics())

