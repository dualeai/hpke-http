/** The frozen signed key. This package cannot sign, and the Rust tests check the key record. */
import { readFileSync } from "node:fs";

const file = JSON.parse(readFileSync(new URL("../../rust/hpke-http/tests/vectors/key-discovery-v3.json", import.meta.url)));
const bytes = (hex) => Uint8Array.from(Buffer.from(hex, "hex"));

export const signedKey = {
  root: file.root_public_key_pem,
  privateKey: file.server_private_key_pem,
  publicKey: file.server_public_key_pem,
  recordPem: file.key_record_pem,
  keyId: bytes(file.key_id),
  record: bytes(file.record),
  useForSeconds: file.use_for_s,
  longRecord: bytes(file.long_record),
  longUseForSeconds: file.long_use_for_s,
  expiresAt: file.expires_at,
};

/** A root of the right form that signed nothing. */
export const otherRoot = signedKey.root.split("\n").with(5, "A".repeat(64)).join("\n");
