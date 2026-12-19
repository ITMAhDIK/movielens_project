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


def test_product_text_analysis_uses_online_retail_descriptions():
    from retail.src.modeling import product_text_analysis

    rows = []
    descriptions = [
        "RED CERAMIC COFFEE MUG", "RED CERAMIC TEA CUP",
        "BLUE CERAMIC COFFEE MUG", "BLUE CERAMIC TEA CUP",
        "RED FLORAL COFFEE MUG", "BLUE FLORAL TEA CUP",
        "VINTAGE GLASS STORAGE JAR", "VINTAGE GLASS COOKIE JAR",
    ]
    for i, description in enumerate(descriptions):
        for invoice_no in range(3):
            rows.append({
                "StockCode": f"P{i}", "Description": description,
                "Invoice": f"{i}-{invoice_no}", "Customer ID": str(i + 1),
                "InvoiceDate": pd.Timestamp("2011-01-01") + pd.Timedelta(days=invoice_no),
                "Revenue": 5.0, "Quantity": 1, "Country": "UK",
            })
    result = product_text_analysis(pd.DataFrame(rows), top_n_products=8)
    assert result["status"] == "ok"
    assert result["products_analyzed"] == 8
    assert result["vocabulary_size"] > 0
    assert result["svd_components"] >= 2
    assert result["recommendations"]
    assert all("similarity" in r for item in result["recommendations"]
               for r in item["recommendations"])
