import boto3
from botocore import UNSIGNED
from botocore.config import Config


def list_postprocessed_zarr_folders(location):
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

    if location.startswith("s3://"):
        location_no_s3 = location[len("s3://"):]
    else:
        location_no_s3 = location
    loc_split = location_no_s3.split("/")
    bucket = loc_split[0]
    session = "/".join(loc_split[1:])
    if session[-1] == "/":
        session = session[:-1]

    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(
        Bucket=bucket,
        Prefix=f"{session}/postprocessed/",
        Delimiter="/",
    )
    zarr_folders = []
    for page in pages:
        for prefix in page.get("CommonPrefixes", []):
            prefix_str = prefix["Prefix"]
            if prefix_str.endswith(".zarr/") or prefix_str.endswith(".zarr/"):
                zarr_folders.append(f"s3://{bucket}/{prefix_str}")
    return zarr_folders


def get_all_ecephys_derived(
    client, additional_includes_in_name: str | None = None, version: str = "v2"
) -> list[dict]:
    """Get a limited set of all records from the database.

    Returns
    -------
    list[dict]
        List of records, limited to 50 entries.
    additional_includes_in_name : str, optional
        Comma-separated list of additional fields to include in the results, by default None
    """
    filter_query = {
        "$or": [
            {"data_description.modality.abbreviation": "ecephys"},
            {"data_description.modalities.abbreviation": "ecephys"},
        ],
        "data_description.data_level": "derived",
    }
    responses = client.retrieve_docdb_records(
        filter_query=filter_query,
    )
    responses_filt = []
    if additional_includes_in_name:
        additional_fields = [field.strip() for field in additional_includes_in_name.split(",")]
        for record in responses:
            for field in additional_fields:
                if field in record["name"]:
                    responses_filt.append(record)
    else:
        responses_filt = responses
    return responses_filt
