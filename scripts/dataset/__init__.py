"""Mangkokpedia dataset builder.

Auto-download foto dari sumber CC/free-license, simpan ke staging CSV
dengan label tentatif (kosong = perlu review). Setelah review manual,
``promote.py`` memindahkan baris berlabel ke ``labels.csv`` resmi.

Sumber yang didukung:
    * wikimedia    -- MediaWiki Action API, tanpa API key
    * openverse    -- Openverse REST API, tanpa API key
    * unsplash     -- Unsplash REST API, env UNSPLASH_ACCESS_KEY
    * pexels       -- Pexels REST API, env PEXELS_API_KEY
    * pixabay      -- Pixabay REST API, env PIXABAY_API_KEY
"""
