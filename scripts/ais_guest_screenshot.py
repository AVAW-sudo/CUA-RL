"""Read one fresh OSWorld Ubuntu X11 frame, including the guest server's cursor."""
import base64
import io
import json
import os
import struct
import sys

from Xlib import display


def cursor_metadata():
    # XFixes supplies pointer position and the current shape in one reply.
    from Xlib.ext import xfixes
    connection = display.Display()
    try:
        root = connection.screen().root
        geometry = root.get_geometry()
        xfixes.query_version(connection)
        cursor = xfixes.get_cursor_image(connection, root)
        pixels = struct.pack(f'<{cursor.width * cursor.height}I', *cursor.cursor_image)
        return dict(screen=[geometry.width, geometry.height], position=[cursor.x, cursor.y],
                    size=[cursor.width, cursor.height], bgra=base64.b64encode(pixels).decode('ascii'))
    finally:
        connection.close()


def full_frame():
    from PIL import Image, ImageGrab
    sys.path.insert(0, '/home/user/server')
    from pyxcursor import Xcursor

    screen = ImageGrab.grab(xdisplay=os.environ['DISPLAY'])
    cursor = Image.fromarray(Xcursor().getCursorImageArrayFast())
    connection = display.Display()
    pointer = connection.screen().root.query_pointer()
    connection.close()
    screen.paste(cursor, (pointer.root_x, pointer.root_y), cursor)
    encoded = io.BytesIO()
    screen.save(encoded, format='PNG', compress_level=1)
    sys.stdout.buffer.write(base64.b64encode(encoded.getbuffer()))


if __name__ == '__main__':
    if sys.argv[1:] == ['--cursor-only']:
        print(json.dumps(cursor_metadata()))
    else:
        full_frame()
