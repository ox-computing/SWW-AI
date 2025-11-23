# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.



import socket
import ssl
import os
import sys
from datetime import datetime
from PyQt6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtCore import QUrl
from h2.connection import H2Connection
from h2.events import SettingsAcknowledged, ResponseReceived, DataReceived, RemoteSettingsChanged
from h2.settings import SettingCodes

# Add utils directory for parse_and_generate function
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../utils")))
from htmlparser import parse_and_generate  # Replace with actual function name

SETTINGS_GEN_ABILITY = 0x07
TEMPLATES_DIR = "templates"
IMAGE_SAVE_DIR = "generated_images"


def log(message):
    print(f"[{datetime.now().isoformat()}] {message}")


class GenerativeClient:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.conn = H2Connection()
        self.sock = None
        self.processed_html_path = None  # Store path to processed HTML file
        self.viewer = None

    def connect(self):
        """Establish a connection to the server."""
        sock = socket.create_connection((self.host, self.port))
        context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE  # For self-signed certificates
        self.sock = context.wrap_socket(sock, server_hostname=self.host)

        self.conn.initiate_connection()
        self.conn.update_settings({SETTINGS_GEN_ABILITY: 1})  # Send generative setting
        self.sock.sendall(self.conn.data_to_send())
        log("Generative HTTP/2 client connecting to https://" + self.host + ":" + str(self.port))
        log("Client sent SETTINGS frame")

    def handle_events(self):
        """Handle initial settings negotiation."""
        gen_ability_checked = False

        while True:
            data = self.sock.recv(65535)
            if not data:
                log("No more data received; exiting handle_events.")
                break

            events = self.conn.receive_data(data)
            self.sock.sendall(self.conn.data_to_send())  # Send ACK

            for event in events:
                if isinstance(event, RemoteSettingsChanged):
                    for setting, change in event.changed_settings.items():
                        if setting in SettingCodes._value2member_map_:
                            setting_name = f"{SettingCodes(setting).name} ({setting})"
                        elif setting == SETTINGS_GEN_ABILITY:
                            setting_name = f"GEN_ABILITY ({setting})"
                        else:
                            setting_name = f"UNKNOWN_SETTING_{setting}"
                        log(f"Client received server SETTINGS frame: {{{setting_name}: {change}}}")

                if isinstance(event, SettingsAcknowledged) and not gen_ability_checked:
                    server_settings = self.conn.remote_settings
                    if SETTINGS_GEN_ABILITY in server_settings and server_settings[SETTINGS_GEN_ABILITY] == 1:
                        log("Gen ability confirmed on the client")
                    else:
                        log("Gen ability not confirmed on the client")
                    gen_ability_checked = True

            if str(self.conn.state_machine.state) == "ConnectionState.IDLE" and gen_ability_checked:
                break

    def send_request(self, path="/", end = True):
        """Send an HTTP/2 GET request to fetch `index.html`."""
        stream_id = self.conn.get_next_available_stream_id()
        self.conn.send_headers(
            stream_id,
            [(':method', 'GET'), (':path', path), (':scheme', 'https'), (':authority', self.host)],
            end_stream=end,  # Close the stream
        )
        self.sock.sendall(self.conn.data_to_send())
        self.current_stream_id = stream_id  # Track for response handling
        log(f"Request sent on stream {stream_id}")

    def handle_response(self):
        """Handle the received HTML and process it."""
        received_data = b""
        status_code = None

        while True:
            data = self.sock.recv(65535)
            if not data:
                log("No more data received; exiting handle_response.")
                break

            events = self.conn.receive_data(data)
            self.sock.sendall(self.conn.data_to_send())  # Acknowledge

            for event in events:
                if isinstance(event, ResponseReceived):
                    headers = dict(event.headers)
                    log(f"Response headers: {headers}")
                    status_code = headers.get(b":status", b"0").decode()
                    if status_code == "404":
                        log("Received 404 Not Found from server. Aborting.")
                        self.close()
                        sys.exit(1)
                elif isinstance(event, DataReceived):
                    received_data += event.data

            if received_data:
                self.save_and_process_html(received_data)
                break  # Stop after processing response

    def save_and_process_html(self, content):
        """Save received HTML and process it with `parse_and_generate`."""
        os.makedirs(TEMPLATES_DIR, exist_ok=True)
        html_path = os.path.join(TEMPLATES_DIR, "index_received.html")

        with open(html_path, "wb") as f:
            f.write(content)
        log(f"Saved received HTML to: {html_path}")

        # Process the HTML file
        self.processed_html_path = parse_and_generate(html_path, IMAGE_SAVE_DIR)
        log(f"Processed HTML saved to: {self.processed_html_path}")

        # Launch GUI and render HTML
        self.launch_gui()

    def launch_gui(self):
        """Launch the PyQt6 GUI to render the HTML within a window."""
        if self.processed_html_path and os.path.exists(self.processed_html_path):
            app = QApplication(sys.argv)
            viewer = HTMLViewer(self.processed_html_path)
            viewer.show()
            sys.exit(app.exec())  # Run the event loop
        else:
            log("Error: Processed HTML file not found.")

    def close(self):
        """Close the HTTP/2 connection."""
        self.conn.close_connection()
        self.sock.sendall(self.conn.data_to_send())
        self.sock.close()


class HTMLViewer(QMainWindow):
    """PyQt6 window that renders the processed HTML inside the application."""

    def __init__(self, html_path):
        super().__init__()
        self.setWindowTitle("Generated Web Page")
        self.setGeometry(100, 100, 1200, 800)  # Window size

        # Create a QWebEngineView widget to display HTML
        self.browser = QWebEngineView()
        self.browser.setUrl(QUrl.fromLocalFile(os.path.abspath(html_path)))

        # Set layout
        layout = QVBoxLayout()
        layout.addWidget(self.browser)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)


if __name__ == "__main__":
    client = GenerativeClient("192.168.1.203", 8443)
    client.connect()
    client.handle_events()  # Handle SETTINGS negotiation

    client.send_request()   # Request index.html
    client.handle_response()  # Handle and process the response
    client.close()