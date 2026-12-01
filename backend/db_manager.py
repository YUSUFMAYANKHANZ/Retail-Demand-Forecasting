"""
backend/db_manager.py
---------------------
Database & Backend Engine for SeasonWise Retail Demand & Inventory Assistant.
Provides SQLite database schema, PBKDF2-HMAC-SHA256 password hashing,
role-based access control, safe first-run initialization, and parameterized
CRUD operations for Products, Categories, Suppliers, Sales, and Notifications.
"""

import os
import re
import sqlite3
import hashlib
import hmac
import threading
import pandas as pd

_INIT_LOCK = threading.Lock()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "retail_inventory.db")
CSV_PATH = os.path.join(BASE_DIR, "data", "synthetic_retail_demand.csv")

PBKDF2_ITERATIONS = 260_000
VALID_ROLES = {"user", "manager", "admin"}
MIN_PASSWORD_LENGTH = 8


def get_db_path() -> str:
    """Returns the active SQLite database path (supports SEASONWISE_DB_PATH override)."""
    return os.environ.get("SEASONWISE_DB_PATH", DEFAULT_DB_PATH)


def get_db_connection() -> sqlite3.Connection:
    """Returns a SQLite connection with foreign keys enabled and Row factory."""
    conn = sqlite3.connect(get_db_path(), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a 16-byte cryptographic salt."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")
    if salt is None:
        salt = os.urandom(16).hex()
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PBKDF2_ITERATIONS,
    ).hex()
    return pwd_hash, salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """Verifies a plain password against the stored PBKDF2-HMAC-SHA256 hash."""
    if not password or not stored_hash or not salt:
        return False
    try:
        pwd_hash, _ = hash_password(password, salt=salt)
        return hmac.compare_digest(pwd_hash, stored_hash)
    except (ValueError, TypeError):
        return False


def validate_username(username: str) -> tuple[bool, str]:
    """Validates username format."""
    cleaned = (username or "").strip()
    if len(cleaned) < 3 or len(cleaned) > 32:
        return False, "Username must be between 3 and 32 characters."
    if not re.match(r"^[A-Za-z0-9_.-]+$", cleaned):
        return False, "Username may only contain letters, numbers, '_', '.', or '-'."
    return True, cleaned


def validate_password_strength(password: str) -> tuple[bool, str]:
    """Enforces minimum password strength."""
    if not password or len(password) < MIN_PASSWORD_LENGTH:
        return False, f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    if not any(c.isalpha() for c in password) or not any(c.isdigit() for c in password):
        return False, "Password must contain at least one letter and one number."
    return True, ""


def init_database():
    """Initializes database tables, indexes, and non-credential reference data safely."""
    with _INIT_LOCK:
        conn = get_db_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            # 1. Users table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'manager', 'admin')),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 2. Categories table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 3. Suppliers table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS suppliers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                contact_person TEXT,
                phone TEXT,
                email TEXT,
                lead_time_days INTEGER DEFAULT 7 CHECK (lead_time_days >= 1),
                rating REAL DEFAULT 4.5 CHECK (rating >= 0 AND rating <= 5),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 4. Products table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                category_id INTEGER NOT NULL,
                supplier_id INTEGER,
                unit_price REAL NOT NULL CHECK (unit_price >= 0),
                unit_cost REAL NOT NULL CHECK (unit_cost >= 0),
                holding_cost_annual REAL NOT NULL CHECK (holding_cost_annual >= 0),
                ordering_cost REAL DEFAULT 50.0 CHECK (ordering_cost >= 0),
                current_stock INTEGER NOT NULL DEFAULT 0 CHECK (current_stock >= 0),
                min_stock INTEGER DEFAULT 50 CHECK (min_stock >= 0),
                max_stock INTEGER DEFAULT 1000 CHECK (max_stock >= 0),
                lead_time_days INTEGER DEFAULT 7 CHECK (lead_time_days >= 1),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (category_id) REFERENCES categories (id) ON DELETE RESTRICT,
                FOREIGN KEY (supplier_id) REFERENCES suppliers (id) ON DELETE SET NULL
            )
            """)

            # 5. Sales / Historical Demand table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS sales_demand (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                year INTEGER NOT NULL,
                month INTEGER NOT NULL CHECK (month BETWEEN 1 AND 12),
                month_name TEXT NOT NULL,
                season TEXT NOT NULL,
                category_name TEXT NOT NULL,
                product_name TEXT,
                units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
                unit_price REAL,
                unit_cost REAL,
                revenue REAL,
                gross_profit REAL
            )
            """)

            # 6. Inventory Transactions table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id INTEGER NOT NULL,
                transaction_type TEXT NOT NULL CHECK (transaction_type IN ('IN', 'OUT', 'ADJUSTMENT')),
                quantity INTEGER NOT NULL,
                reference_notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (product_id) REFERENCES products (id) ON DELETE CASCADE
            )
            """)

            # 7. Notifications & Alerts table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_type TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                severity TEXT DEFAULT 'warning' CHECK (severity IN ('info', 'warning', 'critical')),
                is_read INTEGER DEFAULT 0 CHECK (is_read IN (0, 1)),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Performance indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_products_category ON products(category_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sales_cat_date ON sales_demand(category_name, date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_notifications_read ON notifications(is_read, id DESC)")

            # Optional environment-based first-run admin bootstrap (never hardcoded)
            cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'")
            if cursor.fetchone()[0] == 0:
                env_user = os.environ.get("SEASONWISE_ADMIN_USERNAME", "").strip()
                env_pass = os.environ.get("SEASONWISE_ADMIN_PASSWORD", "")
                env_email = os.environ.get("SEASONWISE_ADMIN_EMAIL", "").strip()
                if env_user and env_pass:
                    ok_u, clean_u = validate_username(env_user)
                    ok_p, _ = validate_password_strength(env_pass)
                    if ok_u and ok_p:
                        pwd_hash, salt = hash_password(env_pass)
                        cursor.execute(
                            """
                            INSERT OR IGNORE INTO users (username, full_name, email, password_hash, salt, role)
                            VALUES (?, ?, ?, ?, ?, 'admin')
                            """,
                            (
                                clean_u,
                                "System Administrator",
                                (env_email or f"{clean_u.lower()}@seasonwise.local").lower(),
                                pwd_hash,
                                salt,
                            ),
                        )

            # Seed Default Suppliers if empty
            cursor.execute("SELECT COUNT(*) FROM suppliers")
            if cursor.fetchone()[0] == 0:
                cursor.executemany(
                    """
                    INSERT OR IGNORE INTO suppliers (name, contact_person, phone, email, lead_time_days, rating)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("Apex Food Distributors", "David Miller", "+1-800-555-0101", "orders@apexfoods.com", 5, 4.8),
                        ("StyleHub Apparel Mills", "Sophia Chen", "+1-800-555-0102", "sales@stylehub.com", 12, 4.6),
                        ("ElectroTech Global", "Marcus Vance", "+1-800-555-0103", "supply@electrotech.com", 8, 4.7),
                        ("Summit Outdoor Supplies", "Liam Walker", "+1-800-555-0104", "liam@summitoutdoor.com", 6, 4.9),
                        ("Prime Home & Kitchen Goods", "Elena Rossi", "+1-800-555-0105", "support@primehome.com", 7, 4.5),
                    ],
                )

            # Seed Categories & Products if empty
            cursor.execute("SELECT COUNT(*) FROM categories")
            if cursor.fetchone()[0] == 0:
                cat_meta = {
                    "Food & Beverages": ("Cold drinks, ice creams, juices, teas, pantry staples", 1, "FNB-001", 25.0, 15.0, 18.0, 350),
                    "Clothing": ("Seasonal apparel, sweaters, jackets, linen, activewear", 2, "CLO-001", 55.0, 32.0, 26.4, 280),
                    "Electronics": ("Appliances, ACs, heaters, smartphones, entertainment gear", 3, "ELE-001", 180.0, 120.0, 54.0, 160),
                    "Sports & Outdoor": ("Umbrellas, rain gear, hiking equipment, athletic wear", 4, "SPO-001", 45.0, 26.0, 21.6, 120),
                    "Home & Kitchen": ("Cookware, storage jars, beverage makers, dining sets", 5, "HAK-001", 40.0, 24.0, 19.2, 190),
                }
                for cat_name, (cat_desc, sup_id, sku, price, cost, hold, stock) in cat_meta.items():
                    cursor.execute("INSERT OR IGNORE INTO categories (name, description) VALUES (?, ?)", (cat_name, cat_desc))
                    cursor.execute("SELECT id FROM categories WHERE name = ?", (cat_name,))
                    cat_id = cursor.fetchone()["id"]
                    cursor.execute(
                        """
                        INSERT OR IGNORE INTO products (sku, name, category_id, supplier_id, unit_price, unit_cost, holding_cost_annual, ordering_cost, current_stock, min_stock, max_stock, lead_time_days)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (sku, f"{cat_name} Core Line", cat_id, sup_id, price, cost, hold, 45.0, stock, 50, 1000, 7),
                    )

            # Seed Sales / Demand Records from synthetic CSV if available
            cursor.execute("SELECT COUNT(*) FROM sales_demand")
            if cursor.fetchone()[0] == 0 and os.path.exists(CSV_PATH):
                df = pd.read_csv(CSV_PATH)
                rows = [
                    (
                        str(row["Date"]),
                        int(row["Year"]),
                        int(row["Month"]),
                        str(row["Month_Name"]),
                        str(row["Season"]),
                        str(row["Category"]),
                        f"{row['Category']} Core Line",
                        int(row["Units_Sold"]),
                        float(row["Unit_Price"]),
                        float(row["Unit_Cost"]),
                        float(row["Revenue"]),
                        float(row["Gross_Profit"]),
                    )
                    for _, row in df.iterrows()
                ]
                cursor.executemany(
                    """
                    INSERT INTO sales_demand (date, year, month, month_name, season, category_name, product_name, units_sold, unit_price, unit_cost, revenue, gross_profit)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

            # Seed initial alerts
            cursor.execute("SELECT COUNT(*) FROM notifications")
            if cursor.fetchone()[0] == 0:
                cursor.executemany(
                    """
                    INSERT INTO notifications (alert_type, title, message, severity, is_read)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        ("LOW_STOCK", "Sports & Outdoor Stock Warning", "Umbrellas & Raincoats inventory is approaching reorder threshold ahead of Monsoon.", "warning", 0),
                        ("FORECAST_SURGE", "Summer Demand Surge Detected", "Food & Beverages demand is projected to increase in upcoming summer months.", "info", 0),
                        ("REORDER", "Clothing Winter Buffer Reorder", "Winter sweaters & thermal jackets lead time is 12 days. Place replenishment order.", "warning", 0),
                    ],
                )

            conn.commit()
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Authentication & User Management Functions
# ---------------------------------------------------------------------------
def has_admin_user() -> bool:
    """Returns True if at least one admin account exists in the database."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'")
        return cursor.fetchone()[0] > 0
    finally:
        conn.close()


def create_initial_admin(username: str, password: str, full_name: str = "", email: str = "") -> tuple[bool, str]:
    """Creates the very first administrator account during first-run setup."""
    if has_admin_user():
        return False, "An administrator account already exists."
    return register_user(
        username=username,
        password=password,
        full_name=full_name or "System Administrator",
        email=email,
        role="admin",
    )


def authenticate_user(username: str, password: str):
    """Authenticates username/email and password. Returns user dict or None."""
    cleaned = (username or "").strip()
    if not cleaned or not password:
        return None
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, username, full_name, email, password_hash, salt, role FROM users WHERE username = ? OR LOWER(email) = ?",
            (cleaned, cleaned.lower()),
        )
        row = cursor.fetchone()
        if row and verify_password(password, row["password_hash"], row["salt"]):
            return {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"] if row["full_name"] else row["username"].title(),
                "email": row["email"],
                "role": row["role"],
            }
        return None
    finally:
        conn.close()


def register_user(username: str, password: str, full_name: str = "", email: str = "", role: str = "user") -> tuple[bool, str]:
    """Registers a new user account with input and password validation."""
    ok_u, clean_u_or_err = validate_username(username)
    if not ok_u:
        return False, clean_u_or_err
    ok_p, p_err = validate_password_strength(password)
    if not ok_p:
        return False, p_err

    clean_role = (role or "user").strip().lower()
    if clean_role not in VALID_ROLES:
        return False, "Invalid role specified."

    clean_email = (email or f"{clean_u_or_err.lower()}@seasonwise.local").strip().lower()
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        return False, "Please provide a valid email address."

    clean_full = (full_name or clean_u_or_err.title()).strip()
    pwd_hash, salt = hash_password(password)

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO users (username, full_name, email, password_hash, salt, role)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_u_or_err, clean_full, clean_email, pwd_hash, salt, clean_role),
        )
        conn.commit()
        return True, "User registered successfully."
    except sqlite3.IntegrityError:
        return False, "Username or email is already registered."
    except sqlite3.Error:
        return False, "Database error while registering user."
    finally:
        conn.close()


def change_password(username: str, current_password: str, new_password: str) -> tuple[bool, str]:
    """Changes a user's password after verifying their current password."""
    user = authenticate_user(username, current_password)
    if not user:
        return False, "Current password is incorrect."
    ok_p, p_err = validate_password_strength(new_password)
    if not ok_p:
        return False, p_err

    pwd_hash, salt = hash_password(new_password)
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE users SET password_hash = ?, salt = ? WHERE id = ?",
            (pwd_hash, salt, user["id"]),
        )
        conn.commit()
        return True, "Password updated successfully."
    except sqlite3.Error:
        return False, "Database error while updating password."
    finally:
        conn.close()


def get_all_users() -> pd.DataFrame:
    """Returns dataframe of registered users without password hashes or salts."""
    conn = get_db_connection()
    try:
        return pd.read_sql_query(
            "SELECT id, username, full_name, email, role, created_at FROM users ORDER BY id ASC",
            conn,
        )
    finally:
        conn.close()


def update_user_role(user_identifier, new_role: str, actor_role: str = "admin") -> tuple[bool, str]:
    """Updates user authorization role (admin-only, prevents removing the last admin)."""
    if actor_role != "admin":
        return False, "Unauthorized: Only administrators can modify roles."
    clean_role = (new_role or "").strip().lower()
    if clean_role not in VALID_ROLES:
        return False, "Invalid role."

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        if isinstance(user_identifier, int):
            cursor.execute("SELECT id, role FROM users WHERE id = ?", (user_identifier,))
        else:
            cursor.execute("SELECT id, role FROM users WHERE username = ?", (str(user_identifier).strip(),))
        row = cursor.fetchone()
        if not row:
            return False, "User not found."

        if row["role"] == "admin" and clean_role != "admin":
            cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'")
            if cursor.fetchone()[0] <= 1:
                return False, "Cannot demote the last remaining administrator."

        cursor.execute("UPDATE users SET role = ? WHERE id = ?", (clean_role, row["id"]))
        conn.commit()
        return True, "Role updated successfully."
    except sqlite3.Error:
        return False, "Database error while updating role."
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Products & Categories CRUD
# ---------------------------------------------------------------------------
def get_products_dataframe() -> pd.DataFrame:
    """Returns dataframe of products joined with categories and suppliers."""
    conn = get_db_connection()
    try:
        query = """
        SELECT
            p.id, p.sku, p.name AS product_name, c.name AS category_name,
            s.name AS supplier_name, p.unit_price, p.unit_cost, p.holding_cost_annual,
            p.ordering_cost, p.current_stock, p.min_stock, p.max_stock, p.lead_time_days
        FROM products p
        JOIN categories c ON p.category_id = c.id
        LEFT JOIN suppliers s ON p.supplier_id = s.id
        ORDER BY p.id ASC
        """
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def add_product(
    sku,
    name,
    category_id=None,
    supplier_id=1,
    unit_price=25.0,
    unit_cost=15.0,
    holding_cost_annual=None,
    current_stock=100,
    min_stock=50,
    max_stock=1000,
    lead_time_days=7,
) -> tuple[bool, str]:
    """Adds a new product to inventory with validation and parameterized SQL."""
    clean_sku = (sku or "").strip().upper()
    clean_name = (name or "").strip()
    if not clean_sku or not clean_name:
        return False, "SKU and product name are required."
    if float(unit_cost) < 0 or float(unit_price) < 0 or int(current_stock) < 0:
        return False, "Prices, costs, and stock must be non-negative."

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        if isinstance(category_id, str):
            cursor.execute("SELECT id FROM categories WHERE name = ?", (category_id.strip(),))
            cat_row = cursor.fetchone()
            if cat_row:
                category_id = cat_row["id"]
            else:
                cursor.execute(
                    "INSERT OR IGNORE INTO categories (name, description) VALUES (?, ?)",
                    (category_id.strip(), f"{category_id.strip()} merchandise"),
                )
                category_id = cursor.lastrowid
        elif category_id is None:
            cursor.execute("SELECT id FROM categories ORDER BY id ASC LIMIT 1")
            first_cat = cursor.fetchone()
            category_id = first_cat["id"] if first_cat else 1

        if supplier_id is None:
            cursor.execute("SELECT id FROM suppliers ORDER BY id ASC LIMIT 1")
            first_sup = cursor.fetchone()
            supplier_id = first_sup["id"] if first_sup else None

        unit_cost = float(unit_cost)
        unit_price = float(unit_price)
        if holding_cost_annual is None or float(holding_cost_annual) <= 0:
            holding_cost_annual = round(max(1.0, unit_cost * 0.20), 2)

        cursor.execute(
            """
            INSERT INTO products (sku, name, category_id, supplier_id, unit_price, unit_cost, holding_cost_annual, current_stock, min_stock, max_stock, lead_time_days)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_sku,
                clean_name,
                int(category_id),
                int(supplier_id) if supplier_id is not None else None,
                unit_price,
                unit_cost,
                float(holding_cost_annual),
                int(current_stock),
                max(0, int(min_stock)),
                max(1, int(max_stock)),
                max(1, int(lead_time_days)),
            ),
        )
        conn.commit()
        return True, "Product added successfully."
    except sqlite3.IntegrityError:
        return False, "A product with this SKU already exists."
    except sqlite3.Error:
        return False, "Database error while adding product."
    finally:
        conn.close()


def update_product_stock(product_id: int, new_stock: int, tx_type: str = "ADJUSTMENT", notes: str = "Manual stock update") -> tuple[bool, str]:
    """Updates product current stock and logs an inventory transaction."""
    if int(new_stock) < 0:
        return False, "Stock level cannot be negative."
    if tx_type not in {"IN", "OUT", "ADJUSTMENT"}:
        tx_type = "ADJUSTMENT"

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT current_stock FROM products WHERE id = ?", (int(product_id),))
        row = cursor.fetchone()
        if not row:
            return False, "Product not found."
        old_stock = row["current_stock"]
        diff = int(new_stock) - old_stock
        cursor.execute("UPDATE products SET current_stock = ? WHERE id = ?", (int(new_stock), int(product_id)))
        cursor.execute(
            """
            INSERT INTO inventory_transactions (product_id, transaction_type, quantity, reference_notes)
            VALUES (?, ?, ?, ?)
            """,
            (int(product_id), tx_type, diff, notes),
        )
        conn.commit()
        return True, "Stock updated."
    except sqlite3.Error:
        return False, "Database error while updating stock."
    finally:
        conn.close()


def delete_product(product_id: int) -> bool:
    """Deletes a product by ID."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM products WHERE id = ?", (int(product_id),))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Categories & Suppliers CRUD
# ---------------------------------------------------------------------------
def get_categories() -> list[dict]:
    """Returns list of category dicts."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, description FROM categories ORDER BY name ASC")
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_suppliers() -> list[dict]:
    """Returns list of supplier dicts."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, name, contact_person, phone, email, lead_time_days, rating FROM suppliers ORDER BY name ASC"
        )
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def add_supplier(name: str, contact_person: str, phone: str, email: str, lead_time_days: int, rating: float = 4.5) -> tuple[bool, str]:
    """Adds a new supplier with duplicate protection."""
    clean_name = (name or "").strip()
    if not clean_name:
        return False, "Supplier name is required."
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO suppliers (name, contact_person, phone, email, lead_time_days, rating)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                clean_name,
                (contact_person or "").strip(),
                (phone or "").strip(),
                (email or "").strip().lower(),
                max(1, int(lead_time_days)),
                min(5.0, max(0.0, float(rating))),
            ),
        )
        conn.commit()
        return True, "Supplier registered successfully."
    except sqlite3.IntegrityError:
        return False, "A supplier with this name already exists."
    except sqlite3.Error:
        return False, "Database error while registering supplier."
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Notifications & Alerts
# ---------------------------------------------------------------------------
def get_notifications(unread_only: bool = False) -> pd.DataFrame:
    """Returns recent notifications."""
    conn = get_db_connection()
    try:
        q = "SELECT id, alert_type, title, message, severity, is_read, created_at FROM notifications"
        if unread_only:
            q += " WHERE is_read = 0"
        q += " ORDER BY id DESC LIMIT 20"
        return pd.read_sql_query(q, conn)
    finally:
        conn.close()


def mark_notification_read(notif_id: int) -> bool:
    """Marks a notification as read."""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("UPDATE notifications SET is_read = 1 WHERE id = ?", (int(notif_id),))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def create_notification(alert_type: str, title: str, message: str, severity: str = "warning") -> bool:
    """Creates a new notification alert if an identical unread alert does not already exist."""
    clean_sev = severity if severity in {"info", "warning", "critical"} else "warning"
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM notifications WHERE title = ? AND is_read = 0 LIMIT 1",
            (title,),
        )
        if cursor.fetchone():
            return False
        cursor.execute(
            """
            INSERT INTO notifications (alert_type, title, message, severity, is_read)
            VALUES (?, ?, ?, ?, 0)
            """,
            (alert_type, title, message, clean_sev),
        )
        conn.commit()
        return True
    finally:
        conn.close()
