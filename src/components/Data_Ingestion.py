import os 
import sys
from src.exception import CustomException
from src.logger import logging
import pandas as pd

from sklearn.model_selection import train_test_split
from dataclasses import dataclass

from src.components.Data_transformation import DataTransformation
from src.components.Data_transformation import DataTransformationConfig

from src.components.model_trainer import ModelTrainerConfig
from src.components.model_trainer import ModelTrainer

@dataclass
class DataIngestionConfig:
    train_data_path:str = os.path.join('Artifact',"train.csv")
    test_data_path:str = os.path.join("Artifact","test.csv")
    raw_data_path:str = os.path.join("Artifact","raw.csv")


class DataIngestion:
     
  def __init__(self):
    self.Ingestion_config = DataIngestionConfig()

  def initiata_data_Ingestion(self):
   logging.info("The starting of the data Ingestion")
   try:
     df = pd.read('Notebook\Data\stud.csv')
     logging.info("Read the dataset from the csv file")
     os.makedirs(os.path.dirname(self.Ingestion_config.train_data_path))
     df.to_csv(self.Ingestion_config.raw_data_path,index=False,header=True)

     logging.info("Train Test Splitt")

     train_set,test_set = train_test_split(df,test_size=0.2,random_state=42)
     train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
     test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)

     logging.info("The DataIngestion Was Completed")

     return(
       self.Ingestion_config.test_data_path,
       self.Ingestion_config.test_data_path
     )
   except Exception as e:
     raise CustomException(sys,e)

if __name__=="__main__":
  obj = DataIngestion()
  train_data , test_data = obj.initiata_data_Ingestion()
  data_transformation=DataTransformation()
  train_arr,test_arr,_=data_transformation.initiate_data_transformation(train_data,test_data)

  modeltrainer=ModelTrainer()
  print(modeltrainer.initiate_model_trainer(train_arr,test_arr))