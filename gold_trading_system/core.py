"""Shared types. Direction is the string 'BUY' or 'SELL' everywhere."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

BUY="BUY"; SELL="SELL"
def opposite(d:str)->str: return SELL if d==BUY else BUY
def sign(d:str)->int: return 1 if d==BUY else -1
def utcnow()->datetime: return datetime.now(timezone.utc)

@dataclass
class Signal:
    direction:str; entry:float; stop_loss:float; take_profit:float
    timestamp:Any=None; strategy:str="unknown"; quality:float=0.0
    reasons:list[str]=field(default_factory=list); symbol:str="XAUUSD"
    @property
    def risk_distance(self)->float: return abs(self.entry-self.stop_loss)
    @property
    def reward_distance(self)->float: return abs(self.take_profit-self.entry)
    @property
    def rr(self)->float: return self.reward_distance/self.risk_distance if self.risk_distance else 0.0
    def fingerprint(self)->str:
        return f"{self.strategy}|{self.symbol}|{self.direction}|{self.timestamp}|{self.entry:.5f}|{self.stop_loss:.5f}|{self.take_profit:.5f}"
    def to_dict(self)->dict: d=asdict(self); d["timestamp"]=str(self.timestamp); d["rr"]=self.rr; return d

@dataclass
class SymbolSpecs:
    symbol:str="XAUUSD"; point:float=0.01; digits:int=2; contract_size:float=100.0
    tick_size:float=0.01; tick_value:float=1.0  # account-currency value of one tick per 1.0 lot
    volume_min:float=0.01; volume_max:float=50.0; volume_step:float=0.01
    stops_level_points:int=0; freeze_level_points:int=0; filling_mode:int=1
    currency_profit:str="USD"; currency_base:str="XAU"; currency_margin:str="USD"
    def value_per_price_unit(self, conversion_rate:float=1.0)->float:
        """Account-currency P/L per 1.0 lot for a 1.0 price move.
        tick_value is per tick_size; conversion_rate converts tick_value currency
        to account currency (1.0 when tick_value already in account currency, as MT5 reports)."""
        if self.tick_size<=0: raise ValueError("tick_size must be positive")
        return (self.tick_value/self.tick_size)*conversion_rate
    def points_to_price(self, points:float)->float: return points*self.point
    def price_to_points(self, price_distance:float)->float: return price_distance/self.point if self.point else 0.0

@dataclass
class AccountInfo:
    login:int=0; balance:float=0.0; equity:float=0.0; margin:float=0.0; margin_free:float=0.0
    currency:str="EUR"; leverage:int=500; server:str=""; company:str=""; trade_mode:int|None=None
    # MT5 ACCOUNT_TRADE_MODE: 0=demo,1=contest,2=real
    @property
    def is_demo(self)->bool:
        if self.trade_mode is not None: return self.trade_mode==0
        return "demo" in (self.server or "").lower()

@dataclass
class Tick:
    time:Any; bid:float; ask:float; last:float=0.0; volume:float=0.0
    @property
    def spread(self)->float: return self.ask-self.bid
    @property
    def mid(self)->float: return (self.ask+self.bid)/2

@dataclass
class Position:
    ticket:int; symbol:str; direction:str; volume:float; price_open:float
    stop_loss:float=0.0; take_profit:float=0.0; profit:float=0.0; swap:float=0.0
    commission:float=0.0; magic:int=0; comment:str=""; time_open:Any=None
    def to_dict(self)->dict: d=asdict(self); d["time_open"]=str(self.time_open); return d

@dataclass
class OrderResult:
    ok:bool; retcode:int=0; order:int=0; deal:int=0; volume:float=0.0; price:float=0.0
    comment:str=""; request:dict=field(default_factory=dict)
    def to_dict(self)->dict: return asdict(self)
