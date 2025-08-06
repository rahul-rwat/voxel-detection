import csv

# Define the input and output file paths
input_file = '/home/rahul/Desktop/DATA/Facebook Leak [2019][533M Records][106 Countries]/India/India 1.txt'
output_file = '/home/rahul/Desktop/DATA/Facebook Leak [2019][533M Records][106 Countries]/India/output.csv'

# Define the headers based on the observed fields
headers = [
    "ID1", "ID2", "FirstName", "LastName", "Gender",
    "Location1", "Location2", "MaritalStatus", "Occupation",
    "Date", "Email", "Extra"
]

# Read the input file and process each line
with open(input_file, 'r', encoding='utf-8') as infile, \
     open(output_file, 'w', newline='', encoding='utf-8') as outfile:
    writer = csv.writer(outfile)
    writer.writerow(headers)
    for line in infile:
        # Remove leading/trailing whitespace and split by colon
        fields = line.strip().split(':')
        # Pad the row if it has fewer than 12 fields
        fields += [''] * (len(headers) - len(fields))
        # Truncate if there are more than 12 fields
        writer.writerow(fields[:len(headers)])
