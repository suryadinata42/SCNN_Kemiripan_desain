from functools import wraps
from flask import session, redirect, url_for, flash


def admin_required(view_func):
    """Melindungi halaman/endpoint Admin agar hanya bisa diakses setelah login."""

    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if not session.get("admin_id"):
            flash("Silakan login terlebih dahulu untuk mengakses Portal Admin.", "warning")
            return redirect(url_for("admin.login"))
        return view_func(*args, **kwargs)

    return wrapped_view
