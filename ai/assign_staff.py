import config

def assign_staff(category):

    with config.db() as connection:
        return _pick_staff(connection.cursor(), category)


def _pick_staff(cursor, category):

    cursor.execute("""
    SELECT name
    FROM staff
    WHERE department=?
    """, (category,))

    staffs = cursor.fetchall()

    if len(staffs) == 0:
        return "Not Available"

    best_staff = None
    minimum = 999999

    for staff in staffs:

        staff_name = staff[0]

        cursor.execute("""
        SELECT COUNT(*)
        FROM complaints
        WHERE assigned_to=?
        AND status='Pending'
        """, (staff_name,))

        count = cursor.fetchone()[0]

        if count < minimum:
            minimum = count
            best_staff = staff_name

    return best_staff