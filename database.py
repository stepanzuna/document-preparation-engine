import sqlite3
from datetime import datetime
import json
from typing import List, Dict, Optional, Any

class DatabaseManager:
    def __init__(self, db_path: str = "history.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialize the database with the required table."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                processed_date TIMESTAMP NOT NULL,
                markdown_content TEXT NOT NULL,
                source_metadata TEXT
            )
        ''')
        conn.commit()
        conn.close()

    def save_document(self, filename: str, markdown_content: str, metadata: Optional[Dict] = None) -> int:
        """Save a processed document to the database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        metadata_json = json.dumps(metadata) if metadata else "{}"
        processed_date = datetime.now()
        
        cursor.execute('''
            INSERT INTO docs (filename, processed_date, markdown_content, source_metadata)
            VALUES (?, ?, ?, ?)
        ''', (filename, processed_date, markdown_content, metadata_json))
        
        doc_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return doc_id

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Retrieve all documents (summary only)."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, filename, processed_date 
            FROM docs 
            ORDER BY processed_date DESC
        ''')
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a specific document by ID."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM docs WHERE id = ?', (doc_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            result = dict(row)
            # Parse metadata back to dict
            if result.get('source_metadata'):
                try:
                    result['source_metadata'] = json.loads(result['source_metadata'])
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse metadata JSON for doc_id {doc_id}: {e}")
                    result['source_metadata'] = {}
            return result
        return None

    def update_document_filename(self, doc_id: int, new_filename: str):
        """Update the filename of a document."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('UPDATE docs SET filename = ? WHERE id = ?', (new_filename, doc_id))
        conn.commit()
        conn.close()

    def update_document_content(self, doc_id: int, new_content: str):
        """Update the markdown content of a document."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('UPDATE docs SET markdown_content = ? WHERE id = ?', (new_content, doc_id))
        conn.commit()
        conn.close()

    def delete_document(self, doc_id: int):
        """Delete a document by ID."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM docs WHERE id = ?', (doc_id,))
        conn.commit()
        conn.close()
