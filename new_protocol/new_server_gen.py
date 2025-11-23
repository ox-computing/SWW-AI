# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import asyncio
import ssl
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import RequestReceived, SettingsAcknowledged

SETTINGS_GEN_ABILITY = 0x07

async def handle_client(reader, writer):
    config = H2Configuration(client_side=False)
    conn = H2Connection(config=config)
    conn.initiate_connection()

    # Server declares its generative ability
    conn.update_settings({SETTINGS_GEN_ABILITY: 1})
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
                if isinstance(event, SettingsAcknowledged) and not settings_acknowledged:
                    # Check if the client supports generative ability
                    client_settings = conn.remote_settings
                    if SETTINGS_GEN_ABILITY in client_settings and client_settings[SETTINGS_GEN_ABILITY] == 1:
                        print("Gen ability confirmed on the server")
                    else:
                        print("Gen ability not confirmed on the server")
                    settings_acknowledged = True
                elif isinstance(event, RequestReceived):
                    # Log the request and send a response
                    stream_id = event.stream_id
                    print(f"Request received on stream {stream_id} with headers: {event.headers}")

                    # Send response headers and data
                    conn.send_headers(stream_id, [(":status", "200"), ("content-type", "text/plain")])
                    conn.send_data(stream_id, b"Hello from the generative server!", end_stream=True)

            # Send pending data to the client
            writer.write(conn.data_to_send())
            await writer.drain()

    except Exception as e:
        print(f"Error: {e}")

    finally:
        writer.close()
        await writer.wait_closed()

async def main():
    server_cert = "keys/cert.pem"
    server_key = "keys/key.pem"

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_context.load_cert_chain(certfile=server_cert, keyfile=server_key)

    server = await asyncio.start_server(handle_client, "localhost", port = 8443, ssl=ssl_context)
    print("Generative HTTP/2 server running on https://localhost:8443")

    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())