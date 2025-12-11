"""
spotify_import.py

Use Spotify's PKCE Authorization Code Flow to:
  1) Log in as a user
  2) Fetch all of their playlists
  3) Fetch all tracks from each playlist

Outputs (saved in OUTPUT_DIR):
  - spotify_playlists.csv
      columns: playlist_name, playlist_id, tracks
  - spotify_tracks_raw.csv
      columns: playlist_id, track_id, track_name, artist, album


  We can NOT fetch audio features, because the /v1/audio-features
  endpoint is now restricted / deprecated for new apps on Spotify Developer.
"""

import os
import time
import base64
import hashlib
import urllib.parse
import webbrowser
from pathlib import Path

import pandas as pd
import requests

# CONFIG

# Where to save outputs (same as in compare_models.py)
OUTPUT_DIR = Path("/Users/zaraumar/Desktop/Docs/RU/fall2025/introToDS/project_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Spotify app credentials
CLIENT_ID = "8dc4a6a0aeea4e2981bc2e1e8de0d3fa"
REDIRECT_URI = "http://127.0.0.1:5173/callback"

SCOPES = (
    "user-read-email "
    "user-read-private "
    "user-library-read "
    "playlist-read-private "
    "playlist-read-collaborative "
    "user-read-recently-played"
)

# ***********PKCE HELPER FUNCTIONS*************

def generate_pkce_pair():
    '''
    get (code_verifier, code_challenge) for PKCE.
    '''
    verifier = base64.urlsafe_b64encode(os.urandom(64)).rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode()).digest()
    ).rstrip(b"=").decode()
    return verifier, challenge

def spotify_auth_url():
    """
    build the Spotify authorize URL (PKCE)
    returns url & code_verifier
    """
    verifier, challenge = generate_pkce_pair()

    params = {
        "client_id": CLIENT_ID,
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
        "scope": SCOPES,
    }

    url = "https://accounts.spotify.com/authorize?" + urllib.parse.urlencode(params)
    return url, verifier

def spotify_exchange_code(code, verifier):

    # exchange the authorization code + code_verifier for the access token

    token_url = "https://accounts.spotify.com/api/token"

    data = {
        "client_id": CLIENT_ID,
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": REDIRECT_URI,
        "code_verifier": verifier,
    }

    res = requests.post(token_url, data=data)

    if res.status_code != 200:
        print("ERROR exchanging code:", res.text)
        raise Exception("Token request failed")

    tokens = res.json()
    print("Token scopes:", tokens.get("scope", "(none)"))
    return tokens


# ********* USER + PLAYLIST HELPERS*****************

def spotify_who_am_i(access_token):
    """
    Print which Spotify account you're authenticated as.
    """
    url = "https://api.spotify.com/v1/me"
    headers = {"Authorization": f"Bearer {access_token}"}

    r = requests.get(url, headers=headers)
    try:
        r.raise_for_status()
    except Exception:
        print("Could not fetch profile:", r.text)
        return None

    profile = r.json()
    print(" SPOTIFY ACCOUNT DETAILS ")
    print(f"Display Name : {profile.get('display_name')}")
    print(f"Username      : {profile.get('id')}")
    print(f"Email        : {profile.get('email')}")

    return profile

def spotify_get_user_playlists(access_token):
    
    #return a list of all playlists for the current user.
    
    headers = {"Authorization": f"Bearer {access_token}"}
    url = "https://api.spotify.com/v1/me/playlists?limit=50"

    playlists = []
    while url:
        r = requests.get(url, headers=headers)
        r.raise_for_status()
        data = r.json()

        playlists.extend(data.get("items", []))
        url = data.get("next")  # pagination

        # tiny pause so no spam
        time.sleep(0.05)

    return playlists

def spotify_get_playlist_tracks(access_token, playlist_id):
    """
    Return ALL!!! tracks from a playlist, handling pagination.
    Filters out local files and podcast episodes.
    """
    headers = {"Authorization": f"Bearer {access_token}"}
    url = f"https://api.spotify.com/v1/playlists/{playlist_id}/tracks"
    params = {"limit": 100, "offset": 0}
    all_tracks = []
    while True:
        r = requests.get(url, headers=headers, params=params)
        if r.status_code == 403:
            print("403 — missing scope for this playlist")
            return []
        if r.status_code != 200:
            print(f"error {r.status_code}: {r.text}")
            return []
        data = r.json()
        for item in data.get("items", []):
            track = item.get("track")
            if not track:
                continue
            # Skip local files (can't be used outside your client)
            if track.get("is_local"):
                continue
            # Skip podcasts
            if track.get("type") != "track":
                continue
            if track.get("id"):
                all_tracks.append(track)
        if data.get("next") is None:
            break
        params["offset"] += params["limit"]
        time.sleep(0.05)
    return all_tracks

# ************ MAIN IMPORT FUNCTION ******************

def run_spotify_import():
    #Generating Spotify login URL
    auth_url, verifier = spotify_auth_url()

    print("OPEN THIS URL IN YOUR BROWSER:\n")
    print(auth_url + "\n")
    # Try auto open in default browser for macOS
    try:
        webbrowser.open(auth_url)
    except Exception:
        pass
    # User pastes ?code= from redirect URL
    code = input("Paste the ?code= from the URL here: ").strip()
    # Exchange authorization code for token
    try:
        tokens = spotify_exchange_code(code, verifier)
    except Exception as e:
        print("\nERROR exchanging code for token:")
        print(e)
        return
    access_token = tokens.get("access_token")
    if not access_token:
        print("No access token returned :(")
        return
    print("\n Token acquired successfully! :D ")
    # Show which account we're using
    spotify_who_am_i(access_token)
    # *****Fetch playlists
    print("Fetching your playlists...")
    try:
        playlists = spotify_get_user_playlists(access_token)
    except Exception as e:
        print("\n Error fetching playlists :'( )")
        print(e)
        return

    playlist_df = pd.DataFrame(
        [
            {
                "playlist_name": p.get("name"),
                "playlist_id": p.get("id"),
                "tracks": p.get("tracks", {}).get("total"),
            }
            for p in playlists
        ]
    )

    playlist_path = OUTPUT_DIR / "spotify_playlists.csv"
    playlist_df.to_csv(playlist_path, index=False)
    print(f" YAY Saved → {playlist_path}")
    # ********* Collect all tracks from all playlists
    print("\Collecting tracks from all playlists...\n")
    all_tracks = []
    for p in playlists:
        name = p.get("name")
        pid = p.get("id")
        #watch lists
        print(f"Playlist: {name}")
        try:
            tracks = spotify_get_playlist_tracks(access_token, pid)
        except Exception as e:
            print(f" Error Collecting tracks for {name}: {e}")
            continue
        for t in tracks:
            all_tracks.append(
                {
                    "playlist_id": pid,
                    "track_id": t.get("id"),
                    "track_name": t.get("name"),
                    "artist": t["artists"][0]["name"] if t.get("artists") else None,
                    "album": t["album"]["name"] if t.get("album") else None,
                }
            )
    track_df = pd.DataFrame(all_tracks)
    tracks_path = OUTPUT_DIR / "spotify_tracks_raw.csv"
    track_df.to_csv(tracks_path, index=False)
    print(f"\n Saved in {tracks_path}")

# *********** MAIN ********* 

if __name__ == "__main__":
    print("Spotify Import: fetch playlists + tracks for your account.\n")
    run_spotify_import()
