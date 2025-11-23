# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.


import socket
import ssl
from datetime import datetime
from h2.connection import H2Connection
from h2.events import SettingsAcknowledged, RemoteSettingsChanged
from h2.settings import SettingCodes


def log(message):
    print(f"[{datetime.now().isoformat()}] {message}")


def main():
    host = "192.168.1.203"
    port = 8443

    log("Non-generative HTTP/2 client connecting to https://192.168.1.203:8443")

    # Establish TCP + TLS connection
    sock = socket.create_connection((host, port))
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE  # For self-signed certs
    tls_sock = context.wrap_socket(sock, server_hostname=host)

    # Set up HTTP/2 connection (without generative ability)
    conn = H2Connection()
    conn.initiate_connection()
    tls_sock.sendall(conn.data_to_send())
    log("Client sent SETTINGS frame")

    settings_acknowledged = False

    # Handle events
    while True:
        data = tls_sock.recv(65535)
        if not data:
            log("No more data received; closing connection.")
            break

        events = conn.receive_data(data)
        tls_sock.sendall(conn.data_to_send())

        for event in events:
            if isinstance(event, RemoteSettingsChanged):
                for setting, change in event.changed_settings.items():
                    if setting in SettingCodes._value2member_map_:
                        setting_name = f"{SettingCodes(setting).name} ({setting})"
                    else:
                        setting_name = f"UNKNOWN_SETTING_{setting}"
                        log(f"Client received server SETTINGS frame: {{{setting_name}: {change}}}")
                        log(f"Client does not recognize {setting_name}, it is ignored.")
                    if setting in SettingCodes._value2member_map_:
                        log(f"Client received server SETTINGS frame: {{{setting_name}: {change}}}")

            if isinstance(event, SettingsAcknowledged) and not settings_acknowledged:
                settings_acknowledged = True

        if str(conn.state_machine.state) == "ConnectionState.IDLE" and settings_acknowledged:
            break

    # Clean shutdown
    conn.close_connection()
    tls_sock.sendall(conn.data_to_send())
    tls_sock.close()
    log("Connection closed")


if __name__ == "__main__":
    main()
