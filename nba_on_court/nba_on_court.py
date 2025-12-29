import warnings
import re
from pathlib import Path
from itertools import product
from urllib.request import urlopen
import tarfile
from functools import lru_cache
from typing import Optional, List, Dict, Union, Sequence
from io import BytesIO, TextIOWrapper
import csv

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv2, commonallplayers
from requests import ConnectionError
from polyleven import levenshtein

warnings.filterwarnings('ignore')

def _convert_clock_to_pcttimestamp(data: pd.DataFrame, column: str) -> pd.Series:
    """Convert PT12M00.00S format to 12:00 format for pbp v3 data

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com
        column (str): name of column with clock time

    Returns:
        pd.Series: formatted time strings (MM:SS)
    """
    # Don't modify the original dataframe's columns
    column_upper = column.upper()
    
    def convert_single(clock_str):
        if pd.isna(clock_str):
            return '0:00'
        
        # Remove 'PT' prefix and 'S' suffix
        clock_str = str(clock_str).replace('PT', '').replace('S', '')
        
        # Split by 'M' to get minutes and seconds
        parts = clock_str.split('M')
        
        if len(parts) == 2:
            minutes = int(parts[0])
            seconds = int(float(parts[1]))
            return f"{minutes}:{seconds:02d}"
        else:
            return '0:00'
    
    # Use the column directly without uppercasing all columns
    if column_upper in data.columns:
        return data[column_upper].apply(convert_single)
    elif column in data.columns:
        return data[column].apply(convert_single)
    else:
        raise ValueError(f"Column '{column}' not found in dataframe")

def _convert_timestring_to_second(data: pd.DataFrame, column: str) -> pd.Series:
    """Converting a string of game time into a numeric of seconds from the start of the game.

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com
        column (str): name of column with game time

    Returns:
        pd.Series: seconds from start of game
    """
    # Make a copy to avoid modifying the original
    data = data.copy()
    data.columns = [x.upper() for x in data.columns]
    s = data.loc[:, column].str.split(pat=":", expand=True).astype('int32')
    s.columns = ["MIN", "SEC"]
    timegame = pd.Series([np.abs((minute * 60 + sec) - 720 * period) if period < 5 \
                              else np.abs((minute * 60 + sec) - (2880 + 300 * (period - 4))) \
                          for (minute, sec, period) in zip(s["MIN"], s["SEC"], data["PERIOD"])])
    return timegame


def _detect_pbp_version(data: pd.DataFrame) -> str:
    """Detect if play-by-play data is v2 or v3 format.
    
    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com
    
    Returns:
        str: 'v2' or 'v3' indicating the API version
    """
    data.columns = [x.upper() for x in data.columns]
    
    # v3 indicators
    has_clock = "CLOCK" in data.columns
    has_actiontype = "ACTIONTYPE" in data.columns
    has_personid = "PERSONID" in data.columns
    
    # v2 indicators
    has_pctimestring = "PCTIMESTRING" in data.columns
    has_eventmsgtype = "EVENTMSGTYPE" in data.columns
    has_player2id = "PLAYER2_ID" in data.columns
    
    # Determine version based on column presence
    if has_clock and has_actiontype:
        return "v3"
    elif has_pctimestring and has_eventmsgtype:
        return "v2"
    else:
        # Score based approach for ambiguous cases
        v3_score = has_clock + has_actiontype + has_personid
        v2_score = has_pctimestring + has_eventmsgtype + has_player2id
        
        if v3_score > v2_score:
            return "v3"
        elif v2_score > v3_score:
            return "v2"
        else:
            raise ValueError("Unable to determine play-by-play version from columns")


def _extract_incoming_player_v3(description: str) -> Optional[str]:
    """Extract incoming player's last name from v3 substitution description.
    
    Args:
        description (str): Substitution description from v3 play-by-play
    
    Returns:
        Optional[str]: Last name of incoming player, or None if not found
    
    Examples:
        >>> _extract_incoming_player_v3("SUB: Curry FOR Thompson")
        'Curry'
        >>> _extract_incoming_player_v3("SUB: James FOR Davis")
        'James'
    """
    if pd.isna(description):
        return None
    
    # Pattern: "SUB: NAME1 FOR NAME2" where NAME1 is coming IN, NAME2 is going OUT
    match = re.search(r'SUB:\s*(\S+)\s+FOR\s+(\S+)', str(description), re.IGNORECASE)
    if match:
        incoming_lastname = match.group(1)
        return incoming_lastname
    
    return None


def _build_lastname_lookup(data: pd.DataFrame, team_id: int) -> Dict[str, List[int]]:
    """Build lookup table: last_name -> list of player_ids from play-by-play data

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com (v3 format)
        team_id (int): Team ID to filter roster

    Returns:
        Dict[str, List[int]]: Dictionary mapping last names to list of player IDs
    """
    data.columns = [x.upper() for x in data.columns]
    
    # Extract all players for this team from the play-by-play data
    team_data = data[data['TEAMID'] == team_id].copy()
    
    # Get unique player ID and name combinations
    player_info = team_data[['PERSONID', 'PLAYERNAME']].drop_duplicates()
    player_info = player_info[player_info['PERSONID'].notna()]
    
    # Extract last names (last word in player name)
    player_info['LAST_NAME'] = player_info['PLAYERNAME'].str.split().str[-1].str.upper()
    
    # Group by last name to create lookup
    lookup = player_info.groupby('LAST_NAME')['PERSONID'].apply(list).to_dict()
    
    return lookup


def _match_lastname_to_id(lastname: str, lookup_dict: Dict[str, List[int]], 
                          context_data: Optional[pd.DataFrame] = None) -> Optional[int]:
    """Match last name to player ID using lookup

    Args:
        lastname (str): Player's last name to match
        lookup_dict (Dict[str, List[int]]): Dictionary mapping last names to player IDs
        context_data (pd.DataFrame): Optional context data for disambiguation. By default, None.

    Returns:
        Optional[int]: Player ID if found, None otherwise
    """
    lastname_upper = lastname.upper()
    
    if lastname_upper not in lookup_dict:
        return None
    
    candidates = lookup_dict[lastname_upper]
    
    if len(candidates) == 1:
        return candidates[0]
    else:
        warnings.warn(f"Multiple players with last name {lastname}: {candidates}")
        return candidates[0]

def _players_in_quater(data: pd.DataFrame, all_id: Optional[np.ndarray] = None) -> np.ndarray:
    """Getting array of PLAYER_ID players who were on court at start of quarter.

    Args:
        data (pd.Dataframe): play-by-play data from stats.nba.com
        all_id (np.array): Array of PLAYER_ID of all players who appeared on court in quarter from nba boxscore.
        Used only when 10 players cannot be retrieved from play-by-play data. By default, None.

    Returns:
        np.array: PLAYER_ID of players on court at beginning of quarter.
    """
    data.columns = [x.upper() for x in data.columns]
    if all_id is None:
        pl1_id = data.loc[(~data["EVENTMSGTYPE"].isin([9, 18])) & (~data["PERSON1TYPE"].isin([6, 7])) & \
                          (~pd.isna(data["PLAYER1_NAME"])), "PLAYER1_ID"].unique()
        pl2_id = data.loc[(~data["EVENTMSGTYPE"].isin([9, 18])) & (~data["PERSON2TYPE"].isin([6, 7])) & \
                          (~pd.isna(data["PLAYER2_NAME"])), "PLAYER1_ID"].unique()
        pl3_id = data.loc[(~data["EVENTMSGTYPE"].isin([9, 18])) & (~data["PERSON3TYPE"].isin([6, 7])) & \
                          (~pd.isna(data["PLAYER3_NAME"])), "PLAYER3_ID"].unique()
        all_id = np.unique(np.concatenate((pl1_id, pl2_id, pl3_id)))
        all_id = all_id[(all_id != 0) & (all_id < 1610612737)]

    sub_off = data.loc[data["EVENTMSGTYPE"] == 8, "PLAYER1_ID"].unique()
    sub_on = data.loc[data["EVENTMSGTYPE"] == 8, "PLAYER2_ID"].unique()
    all_id = all_id[~np.in1d(all_id, sub_on[~np.in1d(sub_on, sub_off)])]
    sub_on_off = sub_on[np.in1d(sub_on, sub_off)]

    for i in sub_on_off:
        on = np.min(data.loc[(data["EVENTMSGTYPE"] == 8) & (data["PLAYER2_ID"] == i), "PCTIMESTRING"])
        off = np.min(data.loc[(data["EVENTMSGTYPE"] == 8) & (data["PLAYER1_ID"] == i), "PCTIMESTRING"])
        if off > on:
            all_id = all_id[~np.in1d(all_id, i)]
        elif off == on:
            on_event = np.min(data.loc[(data["EVENTMSGTYPE"] == 8) & (data["PLAYER2_ID"] == i), "EVENTNUM"])
            off_event = np.min(data.loc[(data["EVENTMSGTYPE"] == 8) & (data["PLAYER1_ID"] == i), "EVENTNUM"])
            if off_event > on_event:
                all_id = all_id[~np.in1d(all_id, i)]
    return all_id


def _sort_players(data: pd.DataFrame, all_id: np.ndarray) -> List:
    """Sorting players on court by teams (first away team, then home team)

    Args:
        data (pd.Dataframe): play-by-play data from stats.nba.com
        all_id: unsorted by teams array of PLAYER_ID

    Returns:
`       list: sorted by teams (first away team, then home team) array of PLAYER_ID of players
        on court at beginning of quarter.
    """
    data.columns = [x.upper() for x in data.columns]
    pl1_id = data.loc[(data["PLAYER1_ID"] != 0) & (data["PERSON1TYPE"].isin([4, 5])), ["PLAYER1_ID", "PERSON1TYPE"]] \
        .rename(columns={"PLAYER1_ID": "PLAYER_ID", "PERSON1TYPE": "PERSONTYPE"})
    pl2_id = data.loc[(data["PLAYER2_ID"] != 0) & (data["PERSON2TYPE"].isin([4, 5])), ["PLAYER2_ID", "PERSON2TYPE"]] \
        .rename(columns={"PLAYER2_ID": "PLAYER_ID", "PERSON2TYPE": "PERSONTYPE"})
    pl3_id = data.loc[(data["PLAYER3_ID"] != 0) & (data["PERSON3TYPE"].isin([4, 5])), ["PLAYER3_ID", "PERSON3TYPE"]] \
        .rename(columns={"PLAYER3_ID": "PLAYER_ID", "PERSON3TYPE": "PERSONTYPE"})
    pl_id = np.array(pd.concat([pl1_id, pl2_id, pl3_id], axis=0, ignore_index=True).drop_duplicates() \
                     .sort_values(by="PERSONTYPE", ascending=False).loc[:, "PLAYER_ID"])
    pl_id = [x for x in pl_id if x in all_id]
    return pl_id


def _fill_columns(data: pd.DataFrame, all_id: Union[np.ndarray, List]) -> pd.DataFrame:
    """Adding columns with PLAYER_ID on court

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com
        all_id (np.array): sorted by teams (before away team, after home team) array of PLAYER_ID of players
        on court at beginning of quarter.

    Returns:
        pd.Dataframe: play-by-play data with PLAYER_ID on court
    """
    data.columns = [x.upper() for x in data.columns]
    for i in range(1, 11):
        data.loc[:, "PLAYER" + str(i)] = all_id[i - 1]
        subs = data.loc[(data["EVENTMSGTYPE"] == 8) & (data["PLAYER1_ID"] == data["PLAYER" + str(i)])]
        nsub = subs.shape[0]
        while nsub > 0:
            n = subs.index[0]
            player_on = subs.iloc[0]["PLAYER2_ID"]
            data.loc[n:, "PLAYER" + str(i)] = player_on
            subs = data.loc[(data["EVENTMSGTYPE"] == 8) & (data["PLAYER1_ID"] == data["PLAYER" + str(i)])]
            nsub = subs.shape[0]
    return data


def _players_in_quater_v3(data: pd.DataFrame, all_id: Optional[np.ndarray] = None) -> np.ndarray:
    """Getting array of PLAYER_ID players who were on court at start of quarter (v3 format).

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com (v3 format)
        all_id (np.array): Array of PLAYER_ID of all players who appeared on court in quarter. By default, None.

    Returns:
        np.array: PLAYER_ID of players on court at beginning of quarter.
    """
    data.columns = [x.upper() for x in data.columns]
    
    # Get all unique player IDs from the data
    if all_id is None:
        all_id = data.loc[data['PERSONID'].notna(), 'PERSONID'].unique()
        all_id = all_id[(all_id != 0) & (all_id < 1610612737)]
    
    # Find substitution events
    sub_data = data.loc[data["ACTIONTYPE"] == "Substitution"]
    
    # Players who went OFF court
    sub_off = sub_data["PERSONID"].unique()
    
    # Build lastname lookups for both teams from play-by-play data
    team_ids = data["TEAMID"].unique()
    lastname_lookups = {}
    for team_id in team_ids:
        lastname_lookups[team_id] = _build_lastname_lookup(data, team_id)
    
    # Extract players who came ON court from descriptions
    sub_on = []
    for _, row in sub_data.iterrows():
        incoming_name = _extract_incoming_player_v3(row["DESCRIPTION"])
        if incoming_name:
            # Try to match using the team's lookup
            team_id = row["TEAMID"]
            if team_id in lastname_lookups:
                player_id = _match_lastname_to_id(incoming_name, lastname_lookups[team_id])
                if player_id:
                    sub_on.append(player_id)
    
    sub_on = np.unique(sub_on)
    
    # Remove players who subbed in but never subbed out (weren't starters)
    all_id = all_id[~np.in1d(all_id, sub_on[~np.in1d(sub_on, sub_off)])]
    
    # Handle players who both subbed in AND out
    sub_on_off = sub_on[np.in1d(sub_on, sub_off)]
    
    for player_id in sub_on_off:
        # Find first time they went OFF
        off_events = sub_data[sub_data["PERSONID"] == player_id]
        
        # Find first time they came ON (from descriptions)
        on_rows = []
        for _, row in sub_data.iterrows():
            incoming_name = _extract_incoming_player_v3(row["DESCRIPTION"])
            if incoming_name:
                team_id = row["TEAMID"]
                if team_id in lastname_lookups:
                    matched_id = _match_lastname_to_id(incoming_name, lastname_lookups[team_id])
                    if matched_id == player_id:
                        on_rows.append(row)
        
        if len(on_rows) > 0 and len(off_events) > 0:
            on_time = min([r["PCTIMESTRING"] for r in on_rows])
            off_time = np.min(off_events["PCTIMESTRING"])
            
            if off_time > on_time:
                all_id = all_id[~np.in1d(all_id, player_id)]
            elif off_time == on_time:
                on_event_num = min([r["ACTIONNUMBER"] for r in on_rows])
                off_event_num = np.min(off_events["ACTIONNUMBER"])
                if off_event_num > on_event_num:
                    all_id = all_id[~np.in1d(all_id, player_id)]
    
    return all_id


def _sort_players_v3(data: pd.DataFrame, all_id: np.ndarray) -> List:
    """Sorting players on court by teams (first away team, then home team) for v3 format.

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com (v3 format)
        all_id: unsorted by teams array of PLAYER_ID

    Returns:
        list: sorted by teams (first away team, then home team) array of PLAYER_ID of players
        on court at beginning of quarter.
    """
    data.columns = [x.upper() for x in data.columns]
    
    # Get the two team IDs
    team_ids = data["TEAMID"].unique()
    
    if len(team_ids) != 2:
        # Fallback: return unsorted if not exactly 2 teams
        return [int(x) for x in all_id]
    
    # Determine away vs home team (away team typically appears first in data)
    first_team = data.iloc[0]["TEAMID"]
    away_team = first_team
    home_team = team_ids[team_ids != away_team][0]
    
    # Sort players by team
    away_players = []
    home_players = []
    
    for player_id in all_id:
        # Find which team this player belongs to
        player_data = data[data["PERSONID"] == player_id]
        if len(player_data) > 0:
            player_team = player_data.iloc[0]["TEAMID"]
            if player_team == away_team:
                away_players.append(int(player_id))
            elif player_team == home_team:
                home_players.append(int(player_id))
    
    # Return away team first, then home team
    return away_players + home_players


def _fill_columns_v3(data: pd.DataFrame, all_id: Union[np.ndarray, List]) -> pd.DataFrame:
    """Adding columns with PLAYER_ID on court for v3 format.

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com (v3 format)
        all_id (np.array): sorted by teams (before away team, after home team) array of PLAYER_ID of players
        on court at beginning of quarter.

    Returns:
        pd.DataFrame: play-by-play data with PLAYER_ID on court
    """
    data.columns = [x.upper() for x in data.columns]
    
    # Build lastname lookups for both teams from play-by-play data
    team_ids = data["TEAMID"].unique()
    lastname_lookups = {}
    for team_id in team_ids:
        lastname_lookups[team_id] = _build_lastname_lookup(data, team_id)
    
    for i in range(1, 11):
        data.loc[:, "PLAYER" + str(i)] = all_id[i - 1]
        
        # Find substitutions where current player goes OFF
        subs = data.loc[(data["ACTIONTYPE"] == "Substitution") & 
                       (data["PERSONID"] == data["PLAYER" + str(i)])]
        
        for sub_idx in subs.index:
            sub_row = data.loc[sub_idx]
            
            # Extract incoming player from description
            incoming_name = _extract_incoming_player_v3(sub_row["DESCRIPTION"])
            
            player_on = None
            if incoming_name:
                # Match to player ID using team's lookup
                team_id = sub_row["TEAMID"]
                if team_id in lastname_lookups:
                    player_on = _match_lastname_to_id(incoming_name, lastname_lookups[team_id])
            
            if player_on:
                # Update from this substitution point forward
                data.loc[sub_idx:, "PLAYER" + str(i)] = player_on
            # If we can't identify the incoming player, leave the column as is
            # This prevents infinite loops
    
    return data


def players_on_court(data: pd.DataFrame, **kwargs: Dict[str, float]) -> pd.DataFrame:
    """Adding players on court to play-by-play data from stats.nba.com

    Args:
        data (pd.DataFrame): play-by-play data from stats.nba.com
        **kwargs (Dict): Arbitrary keyword arguments.

    Returns:
        pd.DataFrame: play-by-play data with players on court
    """
    args = kwargs  # ADD THIS LINE - missing variable assignment
    
    # Normalize column names to uppercase for consistency
    data = data.copy()
    data.columns = [x.upper() for x in data.columns]
    
    # Detect API version
    version = _detect_pbp_version(data)
    
    # Normalize time format to seconds
    if "CLOCK" in data.columns:
        # v3 format: convert PT12M00.00S -> 12:00, then add to dataframe before converting to seconds
        data["PCTIMESTRING"] = _convert_clock_to_pcttimestamp(data, "CLOCK")
        # Now convert the time strings to seconds using the full dataframe
        data["PCTIMESTRING"] = _convert_timestring_to_second(data, "PCTIMESTRING")
    elif "PCTIMESTRING" in data.columns and isinstance(data["PCTIMESTRING"].iloc[0], str):
        # v2 format: convert 12:00 -> seconds
        data["PCTIMESTRING"] = _convert_timestring_to_second(data, "PCTIMESTRING")
    else:
        # Already in numeric format, do nothing
        pass
    
    # Determine game_id for API calls
    if "GAME_ID" in data.columns:
        game_id = args.get("game_id", "00" + str(data.GAME_ID.unique()[0]))
    elif "GAMEID" in data.columns:
        game_id = args.get("game_id", "00" + str(data.GAMEID.unique()[0]))
    else:
        game_id = args.get("game_id", None)
    
    d = dict()
    for period in data["PERIOD"].unique():
        df = data.loc[data["PERIOD"] == period]
        
        # Dispatch to v2 or v3 implementation
        if version == "v3":
            all_id = _players_in_quater_v3(df)
            if len(all_id) == 10:
                all_id = _sort_players_v3(df, all_id)
                d[period] = _fill_columns_v3(df, all_id)
            else:
                # Fallback: use boxscore API to get all players
                retry = 0
                bx = ""
                while retry < args.get("retry", 5):
                    try:
                        bx = boxscoretraditionalv2.BoxScoreTraditionalV2(
                            game_id=game_id,
                            start_period=str(period),
                            end_period=str(period),
                            range_type=args.get("range_type", "1"),
                            timeout=args.get("timeout", 10)
                        )
                        break
                    except ConnectionError as e:
                        bx = e
                        retry += 1
                if not isinstance(bx, boxscoretraditionalv2.BoxScoreTraditionalV2):
                    raise ConnectionError(bx)
                player_stats = bx.player_stats.get_data_frame()
                all_id = np.array([player_stats.PLAYER_ID]).ravel()
                all_id = _players_in_quater_v3(df, all_id)
                d[period] = _fill_columns_v3(df, all_id)
        else:
            # v2 implementation
            all_id = _players_in_quater(df)
            if len(all_id) == 10:
                all_id = _sort_players(df, all_id)
                d[period] = _fill_columns(df, all_id)
            else:
                retry = 0
                bx = ""
                while retry < args.get("retry", 5):
                    try:
                        bx = boxscoretraditionalv2.BoxScoreTraditionalV2(
                            game_id=game_id,
                            start_period=str(period),
                            end_period=str(period),
                            range_type=args.get("range_type", "1"),
                            timeout=args.get("timeout", 10)
                        )
                        break
                    except ConnectionError as e:
                        bx = e
                        retry += 1
                if not isinstance(bx, boxscoretraditionalv2.BoxScoreTraditionalV2):
                    raise ConnectionError(bx)
                player_stats = bx.player_stats.get_data_frame()
                all_id = np.array([player_stats.PLAYER_ID]).ravel()
                all_id = _players_in_quater(df, all_id)
                d[period] = _fill_columns(df, all_id)

    return pd.concat(d, axis=0, ignore_index=True).rename(columns={
        "PLAYER1": 'AWAY_PLAYER1',
        "PLAYER2": 'AWAY_PLAYER2',
        "PLAYER3": 'AWAY_PLAYER3',
        "PLAYER4": 'AWAY_PLAYER4',
        "PLAYER5": 'AWAY_PLAYER5',
        "PLAYER6": 'HOME_PLAYER1',
        "PLAYER7": "HOME_PLAYER2",
        "PLAYER8": "HOME_PLAYER3",
        "PLAYER9": "HOME_PLAYER4",
        "PLAYER10": "HOME_PLAYER5"
    })


@lru_cache()
def _cache_player_info(**kwargs: Dict[str, float]) -> commonallplayers.CommonAllPlayers:
    """Getting data on all players in history of NBA

    Args:
        **kwargs (Dict): Arbitrary keyword arguments.

    Returns:
        commonallplayers.CommonAllPlayers: class nba_api with information about all players in NBA history
    """
    args = kwargs
    info = commonallplayers.CommonAllPlayers(
        is_only_current_season=args.get("is_only_current_season", 0),
        league_id=args.get("league_id", "00"),
        season=args.get("season", "2022-23"),
        timeout=args.get("timeout", 10)
    )
    return info


def players_name(id_players: Union[pd.Series, np.ndarray, List],
                 player_data: Optional[pd.DataFrame] = None, **kwargs: Dict[str, float]) -> List:
    """Replacing player's PLAYER_ID with his full name

    Args:
        id_players: List of player IDs on court
        player_data: Data on all players in history of NBA. If None, data is requested from stats.nba.com.
            By default, None.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        list: List of names of players on court
    """
    args = kwargs
    if player_data is None:
        retry = 0
        info = ""
        while retry < args.get("retry", 5):
            try:
                info = _cache_player_info()
                break
            except ConnectionError as e:
                info = e
                retry += 1
        if not isinstance(info, commonallplayers.CommonAllPlayers):
            raise ConnectionError(info)
        player_data = info.common_all_players.get_data_frame()

    player_data.columns = [x.upper() for x in player_data.columns]
    name_players = []
    for player in id_players:
        pl_id = player_data.loc[player_data["PERSON_ID"] == player, "DISPLAY_FIRST_LAST"].reset_index(drop=True)[0]
        name_players.append(pl_id)

    return name_players


def load_nba_data(path: Union[Path, str] = Path.cwd(),
                  seasons: Union[Sequence, int] = range(1996, 2023),
                  data: Union[Sequence, str] = ("datanba", "nbastats", "pbpstats",
                                                "shotdetail", "cdnnba", "nbastatsv3"),
                  seasontype: str = 'rg',
                  league: str = 'nba',
                  untar: bool = False,
                  in_memory: bool = False,
                  use_pandas: bool = True) -> Optional[Union[List, pd.DataFrame]]:
    """
    Loading a nba play-by-play dataset from github repository https://github.com/shufinskiy/nba_data

    Args:
        path (Union[Path, str]): Path where downloaded file should be saved on the hard disk
        seasons (Union[Sequence, int]): Sequence or integer of the year of start of season
        data (Union[Sequence, str]): Sequence or string of data types to load
        seasontype (str): Part of season: rg - Regular Season, po - Playoffs
        league (str): Name league: NBA or WNBA
        untar (bool): Logical: do need to untar loaded archive
        in_memory (bool): Logical: If True dataset is loaded into workflow, without saving file to disk
        use_pandas (bool): Logical: If True dataset is loaded how pd.DataFrame, else List[List[str]]. Ignore if in_memory=False

    Returns:
        Optional[pd.DataFrame, List]: If in_memory=True and use_pandas=True return dataset how pd.DataFrame.
        If use_pandas=False return dataset how List[List[str]]
        If in_memory=False return None
    """
    if isinstance(path, str):
        path = Path(path)
    if isinstance(seasons, int):
        seasons = (seasons,)
    if isinstance(data, str):
        data = (data,)

    if (len(data) > 1) & in_memory:
        raise ValueError("Parameter in_memory=True available only when loading a single data type")

    if seasontype == 'rg':
        need_data = tuple(["_".join([data, str(season)]) for (data, season) in product(data, seasons)])
    elif seasontype == 'po':
        need_data = tuple(["_".join([data, seasontype, str(season)]) \
                           for (data, seasontype, season) in product(data, (seasontype,), seasons)])
    else:
        need_data_rg = tuple(["_".join([data, str(season)]) for (data, season) in product(data, seasons)])
        need_data_po = tuple(["_".join([data, seasontype, str(season)]) \
                              for (data, seasontype, season) in product(data, ('po',), seasons)])
        need_data = need_data_rg + need_data_po
    if league.lower() == 'wnba':
        need_data = ['wnba_' + x for x in need_data]

    check_data = [file + ".csv" if untar else "tar.xz" for file in need_data]
    not_exists = [not path.joinpath(check_file).is_file() for check_file in check_data]

    need_data = [file for (file, not_exist) in zip(need_data, not_exists) if not_exist]

    with urlopen("https://raw.githubusercontent.com/shufinskiy/nba_data/main/list_data.txt") as f:
        v = f.read().decode('utf-8').strip()

    name_v = [string.split("=")[0] for string in v.split("\n")]
    element_v = [string.split("=")[1] for string in v.split("\n")]

    need_name = [name for name in name_v if name in need_data]
    need_element = [element for (name, element) in zip(name_v, element_v) if name in need_data]

    if in_memory:
        if use_pandas:
            table = pd.DataFrame()
        else:
            table = []
    for i in range(len(need_name)):
        with urlopen(need_element[i]) as response:
            if response.status != 200:
                raise Exception(f"Failed to download file: {response.status}")
            file_content = response.read()
            if in_memory:
                with tarfile.open(fileobj=BytesIO(file_content), mode='r:xz') as tar:
                    csv_file_name = "".join([need_name[i], ".csv"])
                    csv_file = tar.extractfile(csv_file_name)
                    if use_pandas:
                        table = pd.concat([table, pd.read_csv(csv_file)], axis=0, ignore_index=True)
                    else:
                        csv_reader = csv.reader(TextIOWrapper(csv_file, encoding="utf-8"))
                        for row in csv_reader:
                            table.append(row)
            else:
                with path.joinpath("".join([need_name[i], ".tar.xz"])).open(mode='wb') as f:
                    f.write(file_content)
                if untar:
                    with tarfile.open(path.joinpath("".join([need_name[i], ".tar.xz"]))) as f:
                        f.extract("".join([need_name[i], ".csv"]), path)

                    path.joinpath("".join([need_name[i], ".tar.xz"])).unlink()
    if in_memory:
        return table
    else:
        return None


def _concat_description(homedescription: pd.Series,
                        neutraldescription: pd.Series,
                        visitordescription: pd.Series) -> pd.Series:
    """
    Merge description columns in nbastats play-by-play-data

    Args:
        homedescription (pd.Series): event description for home team
        neutraldescription (pd.Series): neutral event description
        visitordescription (pd.Series): event description for away team

    Returns:
        pd.Series: columns with merge all description
    """
    return pd.Series([re.sub(r' +', r' ', ' '.join([home, neutral, visit]).strip()) for home, neutral, visit \
                      in zip((homedescription).where(~pd.isna(homedescription), ''),
                             (neutraldescription).where(~pd.isna(neutraldescription), ''),
                             (visitordescription).where(~pd.isna(visitordescription), ''))])


def _transform_nbastats(nbastats: pd.DataFrame) -> pd.DataFrame:
    """
    Convert timestring column to second and merge description columns.

    Args:
        nbastats (pd.DataFrame): nbastats pla-by-play dataframe

    Returns:
        pd.DataFrame: nbastats play-by-play dataframe with update columns
    """
    nbastats['PCTIMESTRING'] = _convert_timestring_to_second(nbastats, 'PCTIMESTRING')
    nbastats['DESCRIPTION'] = _concat_description(nbastats.HOMEDESCRIPTION,
                                                  nbastats.NEUTRALDESCRIPTION,
                                                  nbastats.VISITORDESCRIPTION).str.lower()
    nbastats.drop(columns=['HOMEDESCRIPTION', 'NEUTRALDESCRIPTION', 'VISITORDESCRIPTION'], inplace=True)
    return nbastats


def _transform_pbpstats(pbpstats: pd.DataFrame) -> pd.DataFrame:
    """
    Data transformation pbpstats.com to merge with nbastats data

    Args:
        pbpstats (pd.DataFrame): pbpstats.com play-by-play dataframe

    Returns:
        pd.DataFrame: pbpstats.com play-by-play dataframe with update columns
    """
    pbpstats['ENDTIME'] = _convert_timestring_to_second(pbpstats, 'ENDTIME')
    pbpstats['STARTTIME'] = _convert_timestring_to_second(pbpstats, 'STARTTIME')
    pbpstats['EVENT_IN_POSS'] = pbpstats.groupby('ENDTIME').cumcount()
    pbpstats = pbpstats.sort_values(by=['STARTTIME', 'ENDTIME', 'EVENT_IN_POSS']).reset_index(drop=True)
    pbpstats['DESCRIPTION'] = pd.Series(['' if pd.isna(desc) else desc for desc in pbpstats['DESCRIPTION']])
    pbpstats['DESCRIPTION'] = pd.Series([re.sub(' +', ' ', x) for x in pbpstats['DESCRIPTION']]).str.lower()
    return pbpstats


def left_join_nbastats(nbastats: pd.DataFrame, pbpstats: pd.DataFrame, alpha: int = 5,
                       beta: float = 0.2, debug: bool = False,
                       warnings: bool = False) -> Union[pd.DataFrame, np.ndarray]:
    """
    Left join pbpstats.com play-by-play data to nbastats play-by-play data

    Args:
        nbastats (pd.DataFrame): nbastats play-by-play dataframe
        pbpstats (pd.DataFrame): pbpstats.com play-by-play dataframe
        alpha (int): time range in sec to merge data
        beta (float): max Levenstein distance for merge
        debug (bool): enable debug mode
        warnings (bool): print information about error in merge or not

    Returns:
        Union[pd.DataFrame, np.ndarray]: merge play-by-play dataframe
    """
    verbose_warnings = False

    nbastats = _transform_nbastats(nbastats.reset_index(drop=True))
    pbpstats = _transform_pbpstats(pbpstats.reset_index(drop=True))

    cnt_period = np.max(nbastats['PERIOD'])
    df = pd.DataFrame()
    if debug:
        debug_ind = 0
        db_array = np.zeros(pbpstats.shape[0])
    for nperiod in range(1, cnt_period + 1):
        nba_period = nbastats[nbastats['PERIOD'] == nperiod].reset_index(drop=True)
        pbp_period = pbpstats[pbpstats['PERIOD'] == nperiod].reset_index(drop=True)

        nba_period['STATS_KEY'] = nba_period['GAME_ID'].index
        pbp_period['PBP_KEY'] = pbp_period['GAMEID'].index
        pbp_period['STATS_KEY'] = 0

        for i in range(nba_period.shape[0]):
            time = nba_period['PCTIMESTRING'].iloc[i]
            nba_desc = nba_period['DESCRIPTION'].iloc[i]

            tmp_pbp = pbp_period.loc[(pbp_period['STARTTIME'] < time + alpha) & (pbp_period['ENDTIME'] > time - alpha),
            ['DESCRIPTION', 'PBP_KEY']]
            pbp_desc = tmp_pbp['DESCRIPTION'].reset_index(drop=True)
            pbp_key = tmp_pbp['PBP_KEY'].reset_index(drop=True)

            dist_lev = np.array([levenshtein(nba_desc, pbp_desc[i]) / np.max([len(nba_desc), len(pbp_desc[i])]) \
                                 for i, _ in enumerate(pbp_desc)])

            ind = np.where(dist_lev < beta)[0]
            if len(ind) == 0:
                continue
            elif len(ind) > 1:
                ind_cycle = 0
                for _ in range(len(ind)):
                    if pbp_period.loc[pbp_period['PBP_KEY'] == pbp_key[ind[ind_cycle]], 'STATS_KEY'] \
                            .reset_index(drop=True).iloc[0] == 0:
                        ind = ind[ind_cycle]
                        break
                    ind_cycle += 1
            try:
                ind = ind[0]
            except IndexError:
                pass
            pbp_period.loc[pbp_period['PBP_KEY'] == pbp_key[ind], 'STATS_KEY'] = nba_period['STATS_KEY'].iloc[i]
        try:
            assert len(pbp_period.STATS_KEY) == len(pbp_period.STATS_KEY.unique())
        except AssertionError:
            if warnings:
                verbose_warning = True
        if debug:
            n = pbp_period.STATS_KEY.to_numpy()
            db_array[debug_ind:debug_ind + len(n)] = n
            debug_ind += len(n)
        else:
            df = pd.concat([df,
                            (nba_period
                             .merge(pbp_period.drop(columns=['PERIOD']), how='left',
                                    on='STATS_KEY', suffixes=['_STATS', '_PBP'])
                             .drop(columns=['STATS_KEY', 'PBP_KEY', 'EVENT_IN_POSS']))],
                           axis=0, ignore_index=True)
    if debug:
        if verbose_warnings:
            print('Warning: there may be an error in data')
        return db_array
    else:
        if verbose_warnings:
            print('Warning: there may be an error in data')
        return df


def left_join_pbpstats(nbastats: pd.DataFrame, pbpstats: pd.DataFrame, alpha: int = 5,
                       beta: float = 0.2, debug: bool = False,
                       warnings: bool = False) -> Union[pd.DataFrame, np.ndarray]:
    """
    Left join nbastats play-by-play data to pbpstats.com play-by-play data

    Args:
        nbastats (pd.DataFrame): nbastats play-by-play dataframe
        pbpstats (pd.DataFrame): pbpstats.com play-by-play dataframe
        alpha (int): time range in sec to merge data
        beta (float): max Levenstein distance for merge
        debug (bool): enable debug mode
        warnings (bool): print information about error in merge or not

    Returns:
        Union[pd.DataFrame, np.ndarray]: merge play-by-play dataframe
    """
    verbose_warnings = False

    nbastats = _transform_nbastats(nbastats.reset_index(drop=True))
    pbpstats = _transform_pbpstats(pbpstats.reset_index(drop=True))

    cnt_period = np.max(nbastats['PERIOD'])
    df = pd.DataFrame()
    if debug:
        debug_ind = 0
        db_array = np.zeros(pbpstats.shape[0])
    for nperiod in range(1, cnt_period + 1):
        nba_period = nbastats[nbastats['PERIOD'] == nperiod].reset_index(drop=True)
        pbp_period = pbpstats[pbpstats['PERIOD'] == nperiod].reset_index(drop=True)

        nba_period['STATS_KEY'] = nba_period['GAME_ID'].index + 1
        pbp_period['PBP_KEY'] = pbp_period['GAMEID'].index
        pbp_period['STATS_KEY'] = 1000

        for i in range(pbp_period.shape[0]):
            time = np.array([pbp_period['STARTTIME'].iloc[i], pbp_period['ENDTIME'].iloc[i]])
            pbp_desc = pbp_period['DESCRIPTION'].iloc[i]

            tmp_nba = nba_period.loc[(nba_period['PCTIMESTRING'] > time[0] - alpha) \
                                     & (nba_period['PCTIMESTRING'] < time[1] + alpha),
            ['DESCRIPTION', 'STATS_KEY']]
            nba_desc = tmp_nba['DESCRIPTION'].reset_index(drop=True)
            nba_key = tmp_nba['STATS_KEY'].reset_index(drop=True)

            dist_lev = np.array([levenshtein(pbp_desc, nba_desc[i]) / np.max([len(pbp_desc), len(nba_desc[i])]) \
                                 for i, _ in enumerate(nba_desc)])

            ind = np.where(dist_lev < beta)[0]
            if len(ind) == 0:
                continue
            elif len(ind) > 1:
                ind_cycle = 0
                for _ in range(len(ind)):
                    if pbp_period.loc[pbp_period['STATS_KEY'] == nba_key[ind[ind_cycle]]].shape[0] == 0:
                        ind = ind[ind_cycle]
                        break
                    ind_cycle += 1
            try:
                ind = ind[0]
            except IndexError:
                pass
            pbp_period.loc[pbp_period['PBP_KEY'] == i,
            'STATS_KEY'] = nba_period.loc[nba_period['STATS_KEY'] == nba_key[ind],
            'STATS_KEY'].reset_index(drop=True).iloc[0]

        try:
            assert len(pbp_period.STATS_KEY) == len(pbp_period.STATS_KEY.unique())
        except AssertionError:
            if warnings:
                verbose_warnings = True
        if debug:
            n = pbp_period.STATS_KEY.to_numpy()
            db_array[debug_ind:debug_ind + len(n)] = n
            debug_ind += len(n)
        else:
            df = pd.concat([df,
                            (pbp_period
                             .merge(nba_period.drop(columns=['PERIOD']), how='left',
                                    on='STATS_KEY', suffixes=['_PBP', '_STATS'], sort=True)
                             .drop(columns=['STATS_KEY', 'PBP_KEY', 'EVENT_IN_POSS']))],
                           axis=0, ignore_index=True)
    if debug:
        if verbose_warnings:
            print('Warning: there may be an error in data')
        return db_array
    else:
        if verbose_warnings:
            print('Warning: there may be an error in data')
        return df
