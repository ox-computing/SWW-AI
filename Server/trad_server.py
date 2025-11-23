# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import asyncio
import ssl
from datetime import datetime
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import RequestReceived, SettingsAcknowledged, RemoteSettingsChanged
from h2.settings import SettingCodes


def log(message):
    print(f"[{datetime.now().isoformat()}] {message}")


async def handle_client(reader, writer):
    peername = writer.get_extra_info("peername")
    log(f"Connection received from {peername}")

    config = H2Configuration(client_side=False)
    conn = H2Connection(config=config)
    conn.initiate_connection()
    writer.write(conn.data_to_send())
    log("Server sent SETTINGS frame")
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
                        else:
                            setting_name = f"UNKNOWN_SETTING_{setting}"
                            log(f"Server received client's SETTINGS frame: {{{setting_name}: {change}}}")
                            log(f"Server does not recognize {setting_name}; ignoring as per RFC 7540 §6.5.2")
                        if setting in SettingCodes._value2member_map_:
                            log(f"Server received client's SETTINGS frame: {{{setting_name}: {change}}}")

                if isinstance(event, SettingsAcknowledged) and not settings_acknowledged:
                    settings_acknowledged = True

                elif isinstance(event, RequestReceived):
                    stream_id = event.stream_id
                    log(f"Request received on stream {stream_id} with headers: {event.headers}")
                    conn.send_headers(stream_id, [(':status', '404'), ('content-type', 'text/plain')])
                    conn.send_data(stream_id, b"404 Not Found", end_stream=True)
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

    server = await asyncio.start_server(handle_client, "localhost", 8443, ssl=ssl_context)
    log("Naive HTTP/2 server running on https://localhost:8443")

    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())