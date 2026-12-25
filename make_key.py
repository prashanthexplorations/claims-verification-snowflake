from getpass import getpass
from pathlib import Path
from cryptography.hazmat.primitives import serialization as s
from cryptography.hazmat.primitives.asymmetric import rsa

folder = Path.home() / ".snowflake"
folder.mkdir(exist_ok=True)
path = folder / "rsa_key.p8"
if path.exists():
    raise SystemExit(f"Key already exists: {path}")

passphrase = getpass("Create a passphrase: ")
if not passphrase or passphrase != getpass("Repeat it: "):
    raise SystemExit("Passphrases are empty or don't match. Run again.")

key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
path.write_bytes(key.private_bytes(
    s.Encoding.PEM,
    s.PrivateFormat.PKCS8,
    s.BestAvailableEncryption(passphrase.encode()),
))

pub = key.public_key().public_bytes(
    s.Encoding.PEM, s.PublicFormat.SubjectPublicKeyInfo
).decode()
body = "".join(pub.strip().splitlines()[1:-1])

print(f"\nSNOWFLAKE_PRIVATE_KEY_PATH={path.as_posix()}")
print(f"\nALTER USER MPKUMAR75 SET RSA_PUBLIC_KEY='{body}';")