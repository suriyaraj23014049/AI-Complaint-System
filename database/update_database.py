import sqlite3

connection = sqlite3.connect("company.db")
cursor = connection.cursor()

try:
    cursor.execute("""
    CREATE TABLE staff(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        department TEXT
    )
    """)
    print("Staff table created successfully.")
except Exception as e:
    print(e)

connection.commit()
connection.close()