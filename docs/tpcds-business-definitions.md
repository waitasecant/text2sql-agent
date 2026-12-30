# TPC-DS business definitions (canonical)

The gold SQL for the TPC-DS question set (`evals/datasets/tpcds_questions.yaml`) follows these definitions. Questions tagged `needs:glossary` can't be answered reliably without them.

The M1 baseline does **not** give these to the model, so that M2 can measure what a semantic layer adds. M2 turns this document into the semantic-layer YAML.

| Term | Definition |
|---|---|
| Revenue / sales | Sum of **net paid** (before tax): `ss_net_paid`, `cs_net_paid`, `ws_net_paid` |
| Profit | Sum of net profit: `ss_net_profit`, `cs_net_profit`, `ws_net_profit` |
| Channels | store = `store_sales`, catalog = `catalog_sales`, web = `web_sales`. "Total" across channels = sum of all three |
| Sale date / year / month | Via the `*_sold_date_sk` → `date_dim` join. Sales without a sold date are excluded from time-based questions |
| Store, product, call centre | Dimension rows are **versioned** (slowly changing). Count or group by the business key (`s_store_id`, `i_item_id`, `cc_call_center_id`), not the surrogate `*_sk` |
| Store transaction / basket | One `ss_ticket_number` |
| Web order / catalog order | One `ws_order_number` / `cs_order_number` |
| Average order value (store) | Store revenue ÷ number of distinct tickets |
| Web/catalog customer | The **billing** customer (`ws_bill_customer_sk`, `cs_bill_customer_sk`) |
| Customer location | The customer's **current** address (`c_current_addr_sk`) |
| Demographics of a sale | The demographics recorded on the sale (`ss_cdemo_sk`, `ss_hdemo_sk`), not the customer's current ones |
| Returned sales line | A store sales line with a matching store return on the same ticket and item; web/catalog lines match on order number and item |
| Latest complete year | 2002 (2003 only has a few days of data) |
