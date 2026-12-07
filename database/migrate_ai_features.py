import sqlite3

connection = sqlite3.connect("company.db")
cursor = connection.cursor()

try:
    cursor.execute("ALTER TABLE complaints ADD COLUMN confidence REAL")
    print("Added column: confidence")
except sqlite3.OperationalError:
    print("Column 'confidence' already exists, skipping.")

connection.commit()
connection.close()
print("AI feature migration complete.")