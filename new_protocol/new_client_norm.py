# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

import socket
import ssl
from h2.connection import H2Connection
from h2.events import SettingsAcknowledged, ResponseReceived, DataReceived

class NaiveClient:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.conn = H2Connection()
        self.sock = None

    def connect(self):
        """Establish a connection to the server."""
        sock = socket.create_connection((self.host, self.port))
        context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        self.sock = context.wrap_socket(sock, server_hostname=self.host)

        self.conn.initiate_connection()  # Initiate HTTP/2 connection
        self.sock.sendall(self.conn.data_to_send())

    def handle_events(self):
        """Handle server events such as SETTINGS acknowledgment."""
        while True:
            data = self.sock.recv(65535)
            if not data:
                print("No more data received; exiting handle_events.")
                break  # Exit if no more data is received

            events = self.conn.receive_data(data)
            self.sock.sendall(self.conn.data_to_send())  # Send ACK for any SETTINGS frame

            for event in events:
                if isinstance(event, SettingsAcknowledged):
                    print("Settings acknowledged by the naive client.")
            # Exit loop if connection is idle
            if str(self.conn.state_machine.state) == "ConnectionState.IDLE":
                print("Connection state is IDLE; exiting handle_events.")
                break

    def send_request(self, path="/"):
        """Send an HTTP/2 GET request to the server."""
        stream_id = self.conn.get_next_available_stream_id()
        self.conn.send_headers(
            stream_id,
            [(":method", "GET"), (":path", path), (":scheme", "https"), (":authority", self.host)],
            end_stream=True,  # Close the stream
        )
        self.sock.sendall(self.conn.data_to_send())
        print(f"Request sent on stream {stream_id}")

    def handle_response(self):
        """Handle server response after sending the request."""
        while True:
            data = self.sock.recv(65535)
            if not data:
                print("No more data received; exiting handle_response.")
                break  # Exit if no more data is received

            events = self.conn.receive_data(data)
            self.sock.sendall(self.conn.data_to_send())  # Acknowledge incoming frames

            for event in events:
                if isinstance(event, ResponseReceived):
                    print(f"Response headers: {dict(event.headers)}")
                elif isinstance(event, DataReceived):
                    print(f"Response data: {event.data.decode('utf-8')}")
                    return  # Exit after processing the response
            # Exit loop if connection is idle
            if str(self.conn.state_machine.state) == "ConnectionState.IDLE":
                print("Connection state is IDLE; exiting handle_response.")
                break

    def close(self):
        """Close the HTTP/2 connection."""
        self.conn.close_connection()
        self.sock.sendall(self.conn.data_to_send())
        self.sock.close()


if __name__ == "__main__":
    client = NaiveClient("localhost", 8443)
    client.connect()
    client.handle_events()  # Handle SETTINGS negotiation
    
    client.send_request()   # Send GET request
    client.handle_response()  # Handle server response
    client.close()