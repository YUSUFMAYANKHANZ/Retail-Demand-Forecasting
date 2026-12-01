"""Unit and integration tests for backend/db_manager.py."""

import os
import sys
import tempfile
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend import db_manager as dbm


@pytest.fixture
def temp_db(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.remove(path)  # Ensure fresh creation when DB does not exist
    monkeypatch.setenv("SEASONWISE_DB_PATH", path)
    dbm.init_database()
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_fresh_db_init_and_no_default_admin(temp_db):
    assert os.path.exists(temp_db)
    assert dbm.has_admin_user() is False
    prods = dbm.get_products_dataframe()
    assert len(prods) >= 5
    assert len(dbm.get_categories()) >= 5
    assert len(dbm.get_suppliers()) >= 5


def test_pbkdf2_password_hashing_and_verification():
    h, salt = dbm.hash_password("SecurePass123")
    assert h != "SecurePass123"
    assert len(h) == 64
    assert dbm.verify_password("SecurePass123", h, salt) is True
    assert dbm.verify_password("WrongPass123", h, salt) is False


def test_first_time_admin_and_auth_flow(temp_db):
    ok, _ = dbm.create_initial_admin("root_admin", "AdminPass99", "Root Admin", "root@seasonwise.local")
    assert ok is True
    assert dbm.has_admin_user() is True

    # Cannot create a second initial admin
    ok2, _ = dbm.create_initial_admin("root_admin2", "AdminPass99")
    assert ok2 is False

    # Authenticate valid & invalid
    user = dbm.authenticate_user("root_admin", "AdminPass99")
    assert user is not None
    assert user["role"] == "admin"
    assert dbm.authenticate_user("root_admin", "WrongPass99") is None


def test_registration_password_change_and_rbac(temp_db):
    dbm.create_initial_admin("admin1", "AdminPass99", email="admin1@test.com")
    ok, _ = dbm.register_user("analyst1", "Analyst99", "Analyst One", "a1@test.com", role="user")
    assert ok is True

    # Weak password rejected
    ok_weak, _ = dbm.register_user("analyst2", "short", role="user")
    assert ok_weak is False

    # Change password requires current password
    ok_cp_bad, _ = dbm.change_password("analyst1", "WrongCur1", "NewPass99")
    assert ok_cp_bad is False
    ok_cp_good, _ = dbm.change_password("analyst1", "Analyst99", "NewPass99")
    assert ok_cp_good is True
    assert dbm.authenticate_user("analyst1", "NewPass99") is not None

    # RBAC: non-admin cannot change roles; last admin cannot be demoted
    ok_unauth, _ = dbm.update_user_role("analyst1", "manager", actor_role="user")
    assert ok_unauth is False
    ok_demote, _ = dbm.update_user_role("admin1", "user", actor_role="admin")
    assert ok_demote is False
    ok_promote, _ = dbm.update_user_role("analyst1", "manager", actor_role="admin")
    assert ok_promote is True


def test_product_and_supplier_crud_and_sql_injection_safety(temp_db):
    ok, _ = dbm.add_product("TST-001", "Test Item", "Clothing", current_stock=50, unit_cost=20.0, unit_price=35.0)
    assert ok is True

    # Duplicate SKU prevented
    ok_dup, _ = dbm.add_product("TST-001", "Duplicate Item", "Clothing")
    assert ok_dup is False

    # SQL injection attempt in username is safely parameterized
    assert dbm.authenticate_user("admin' OR '1'='1", "anything") is None
