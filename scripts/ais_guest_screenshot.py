"""Read one fresh OSWorld Ubuntu X11 frame, including the guest server's cursor."""
import base64
import io
import os
import sys

from PIL import Image, ImageGrab
from Xlib import display


if __name__ == '__main__':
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
