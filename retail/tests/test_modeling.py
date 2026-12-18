import pandas as pd
from retail.src.modeling import customer_segmentation, basket_analysis, product_recommendations

def sample_sales():
    rows = []
    for customer in range(1, 16):
        for order in range(3):
            invoice = f"{customer}-{order}"
            date = pd.Timestamp("2011-01-01") + pd.Timedelta(days=customer * 3 + order * 20)
            for product in (["A", "B"] if customer % 2 else ["B", "C"]):
                rows.append({"Customer ID": str(customer), "Invoice": invoice, "InvoiceDate": date,
                             "Revenue": float(5 + customer), "Quantity": 1, "StockCode": product,
                             "Description": product, "Country": "UK"})
    return pd.DataFrame(rows)

def test_customer_segmentation_returns_cluster_profiles():
    result = customer_segmentation(sample_sales())
    assert result["status"] == "ok"
    assert result["selected_k"] >= 2
    assert sum(x["Customers"] for x in result["clusters"]) == 15

def test_basket_rules_and_recommendations_are_structured():
    sales = sample_sales()
    rules = basket_analysis(sales, top_n_products=10)
    recs = product_recommendations(sales, top_n_products=10)
    assert rules["baskets"] > 0
    assert recs["status"] == "ok"
    assert recs["items"]
