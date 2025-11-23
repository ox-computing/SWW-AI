# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import asyncio
import ssl
import os
from datetime import datetime
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import RequestReceived, SettingsAcknowledged, RemoteSettingsChanged
from h2.settings import SettingCodes

SETTINGS_GEN_ABILITY = 0x07
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")

def log(message):
    print(f"[{datetime.now().isoformat()}] {message}")

async def handle_client(reader, writer, end = True):
    peername = writer.get_extra_info("peername")
    log(f"Connection received from {peername}")

    config = H2Configuration(client_side=False)
    conn = H2Connection(config=config)
    conn.initiate_connection()

    # Server declares its generative ability
    conn.update_settings({SETTINGS_GEN_ABILITY: 1})
    log("Server sent SETTINGS frame")
    writer.write(conn.data_to_send())
    await writer.drain()

    settings_acknowledged = False

    try:
        while True:
            data = await reader.read(65535)
            if not data:
                break

            events = conn.receive_data(data)
            for event in events:
                if isinstance(event, RemoteSettingsChanged):
                    for setting, change in event.changed_settings.items():
                        if setting in SettingCodes._value2member_map_:
                            setting_name = f"{SettingCodes(setting).name} ({setting})"
                        elif setting == SETTINGS_GEN_ABILITY:
                            setting_name = f"GEN_ABILITY ({setting})"
                        else:
                            setting_name = f"UNKNOWN_SETTING_{setting}"
                        log(f"Server received client's SETTINGS frame: {{{setting_name}: {change}}}")

                if isinstance(event, SettingsAcknowledged) and not settings_acknowledged:
                    # Confirm if client supports generative ability
                    client_settings = conn.remote_settings
                    if SETTINGS_GEN_ABILITY in client_settings and client_settings[SETTINGS_GEN_ABILITY] == 1:
                        log("Gen ability confirmed on the server")
                    else:
                        log("Gen ability not confirmed on the server")
                    settings_acknowledged = True

                elif isinstance(event, RequestReceived):
                    stream_id = event.stream_id
                    log(f"Request received on stream {stream_id} with headers: {event.headers}")

                    # Serve index.html
                    file_path = os.path.join(TEMPLATES_DIR, "index.html")
                    if os.path.exists(file_path):
                        with open(file_path, "rb") as f:
                            content = f.read()
                        conn.send_headers(stream_id, [(':status', '200'), ('content-type', 'text/html')])
                        conn.send_data(stream_id, content, end_stream=end)
                        log(f"Sent content of {file_path} to stream {stream_id}")
                    else:
                        conn.send_headers(stream_id, [(':status', '404'), ('content-type', 'text/plain')])
                        conn.send_data(stream_id, b"404 Not Found", end_stream=end)
                        log(f"Sent 404 Not Found to stream {stream_id}")

            writer.write(conn.data_to_send())
            await writer.drain()

    except Exception as e:
        log(f"Error: {e}")

    finally:
        writer.close()
        await writer.wait_closed()

async def main():
    server_cert = "keys/cert.pem"
    server_key = "keys/key.pem"

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_context.load_cert_chain(certfile=server_cert, keyfile=server_key)

    server = await asyncio.start_server(handle_client, "localhost", port=8443, ssl=ssl_context)
    log("Generative HTTP/2 server running on https://localhost:8443")

    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
