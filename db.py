import sqlite3
import datetime
import config

def get_conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """
    Initialize the database with the analyses table.
    """
    conn = get_conn()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT,
            platform TEXT,
            title TEXT,
            file_path TEXT,
            prediction_prob_ai REAL,
            prediction_label TEXT,
            model_version TEXT,
            ground_truth_label INTEGER NULL, -- 0=real, 1=ai, NULL=unknown
            created_at DATETIME,
            updated_at DATETIME
        )
    ''')
    
    conn.commit()
    conn.close()
    print(f"Database initialized at {config.DB_PATH}")

def insert_analysis(url, platform, title, file_path, prob_ai, label, model_version):
    """
    Insert search record. Returns the new ID.
    """
    conn = get_conn()
    cursor = conn.cursor()
    
    now = datetime.datetime.now()
    
    cursor.execute('''
        INSERT INTO analyses (
            url, platform, title, file_path, 
            prediction_prob_ai, prediction_label, model_version, 
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (url, platform, title, file_path, prob_ai, label, model_version, now, now))
    
    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id

def get_analysis(id: int):
    """
    Get a single analysis record by ID.
    """
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM analyses WHERE id = ?", (id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def update_file_path(id: int, new_path: str):
    """
    Update the file path for an analysis record.
    """
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("UPDATE analyses SET file_path = ? WHERE id = ?", (new_path, id))
    conn.commit()
    conn.close()

def update_ground_truth(id: int, label: int):
    """
    Update ground_truth_label for an analysis id (0=Real, 1=AI).
    """
    conn = get_conn()
    cursor = conn.cursor()
    
    now = datetime.datetime.now()
    
    cursor.execute('''
        UPDATE analyses 
        SET ground_truth_label = ?, updated_at = ?
        WHERE id = ?
    ''', (label, now, id))
    
    rows_affected = cursor.rowcount
    conn.commit()
    conn.close()
    return rows_affected > 0

def fetch_labeled_samples():
    """
    Returns list of dicts where ground_truth_label is NOT NULL.
    """
    conn = get_conn()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM analyses WHERE ground_truth_label IS NOT NULL")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def fetch_unlabeled_samples(limit: int = 100):
    """
    Returns recent unlabeled samples.
    """
    conn = get_conn()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM analyses 
        WHERE ground_truth_label IS NULL 
        ORDER BY created_at DESC 
        LIMIT ?
    ''', (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]
