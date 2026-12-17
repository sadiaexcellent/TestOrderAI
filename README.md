# OrderAI — Voice-to-Order Management

A 48-hour demo with Streamlit, Groq and GitHub only. No database service, React, FastAPI, paid API or automation platform required.

## Deploy free on Streamlit Community Cloud

1. Create a GitHub repository named OrderAI. Upload app.py, requirements.txt, catalogue.csv, README.md and .gitignore to its root. Do not upload a real API key.
2. Create a Groq key at https://console.groq.com/keys.
3. Sign in at https://share.streamlit.io/ with GitHub. Deploy the repo, branch main, and app.py as the main file.
4. In Advanced settings or App settings > Secrets, add:

```toml
GROQ_API_KEY = "paste-your-own-key-here"
```

5. Deploy. Use the free Groq API plan; free quotas and model access can change. Check https://console.groq.com/docs/rate-limits. The default LLM is openai/gpt-oss-20b; change the model in the sidebar if required. Whisper Large V3 Turbo transcribes audio.

Local option: pip install -r requirements.txt and streamlit run app.py. Use GROQ_API_KEY environment variable or .streamlit/secrets.toml (never commit secrets).

## Demo walkthrough

- Open New order. Use a fictional customer ID. Type: "Bhai, 10 cartons Olpers milk 1L, 5 packets Tapal Danedar 900g aur 20 Dalda cooking oil 1L pouch bhej dena."
- Or record audio / upload a saved voice note, transcribe it, review the text, and understand the order.
- Review each candidate, select the exact product and resolve missing quantities and carton sizes. The 12-unit Olpers 1L carton is illustrative, not verified. Confirm only when every line is correct and available.
- Check the reviewed summary and confirm; invoice and stock update. Download PDF or text summary.
- Select a prior order belonging to that same fictional customer. Ask: "Pichlay order wala bhej dein, bas oil double kar dein." Review the revised order, then confirm again (current prices/stock are checked).
- Try Tapal Danedar 85g (simulated zero stock) and 170g (simulated low stock). Choose an alternative or reduce quantity. Cancel an existing confirmed order to restore reserved units.
- For API issues, manual ordering is available with catalogue search; that is a manual fallback, not an AI simulation.

## Catalogue and limitations

- catalogue.csv contains 1,288 distinct source variants (658 grocery and 630 household), from the two user-provided KK Mart CSV files. Removed 341 repeat rows by Shopify variant ID. Unique app SKU uses variant ID; original SKU and barcode are retained.
- Listed retail price is from source variant price (minor units divided by 100). All source display prices that were present agreed with this value. Actual wholesale price, stock counts and carton counts are unknown and blank; source availability is a boolean, not a quantity.
- Demo selling price equals source retail price. Demo availability uses 120 selling units per product (600 for Olpers milk 1L) except a few intentionally low/zero-stock test products. Only Olpers milk 1L has an assumed demo 12-unit carton. Brand, pack size and category are title/collection-derived, not verified manufacturer classifications; missing details remain blank. Unit price applies to one listed selling unit, which could itself be a multipack.
- All orders and stock updates are in Streamlit session state. Data can be lost on refresh/restart/session disconnection, and is not shared across users. No production authentication, POS, tax logic or durable inventory database. Demo invoices are not tax invoices; use English customer names for PDF legibility.
- No live WhatsApp API integration: upload a saved audio file or paste messages manually. Share summary manually. For .opus audio not accepted by Groq, save/convert to .ogg or .wav first.
- AI extraction can make mistakes; the user must select the exact SKU and confirm the exact quote. Similar products appear as alternatives via local catalogue retrieval; no vector database or external embedding service. No auto-generated price or stock.
- Secrets stay server-side; do not use real customer data. Groq free-tier access and rate limits are external dependencies. Runtime/API calls require your own key and have not been live-tested in this build environment.
