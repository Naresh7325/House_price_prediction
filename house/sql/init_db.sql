CREATE DATABASE IF NOT EXISTS house_price_db;
USE house_price_db;

CREATE TABLE IF NOT EXISTS houses_raw (
  Id INT PRIMARY KEY,
  MSSubClass INT,
  LotArea INT,
  OverallQual INT,
  OverallCond INT,
  YearBuilt INT,
  YearRemodAdd INT,
  MasVnrArea FLOAT,
  ExterQual VARCHAR(10),
  BsmtFinSF1 FLOAT,
  TotalBsmtSF FLOAT,
  GrLivArea FLOAT,
  FullBath INT,
  HalfBath INT,
  BedroomAbvGr INT,
  KitchenAbvGr INT,
  TotRmsAbvGrd INT,
  FireplaceQu VARCHAR(5),
  GarageCars INT,
  GarageArea FLOAT,
  SalePrice FLOAT
  -- You can add more columns depending on dataset columns
);

CREATE TABLE IF NOT EXISTS predictions (
  pred_id INT AUTO_INCREMENT PRIMARY KEY,
  house_id INT,
  predicted_price FLOAT,
  input_json JSON,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
